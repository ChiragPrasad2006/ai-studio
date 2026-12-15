"""Local Studio Orchestrator MCP Server (100% Native Windows, Subprocess-Isolated).

Each heavy model runs inside a standalone batch worker script via subprocess.run()
(launch -> process batch -> exit process) so Windows guarantees 100% VRAM and RAM
cleanup between stages, enforced by a strict <500 MB VRAM check.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal
from xml.etree import ElementTree as ET

# Keep all caches and temp files under the project root.
STUDIO_ROOT = Path(__file__).resolve().parent
CACHE_ROOT = STUDIO_ROOT / ".cache"
for _sub in ("hf", "torch", "pip", "uv", "tmp", "kokoro"):
    (CACHE_ROOT / _sub).mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))
os.environ.setdefault("PIP_CACHE_DIR", str(CACHE_ROOT / "pip"))
os.environ.setdefault("UV_CACHE_DIR", str(CACHE_ROOT / "uv"))
os.environ.setdefault("TMPDIR", str(CACHE_ROOT / "tmp"))
os.environ.setdefault("TEMP", str(CACHE_ROOT / "tmp"))
os.environ.setdefault("TMP", str(CACHE_ROOT / "tmp"))

import psutil
from fastmcp import FastMCP

try:
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None  # type: ignore

WORKERS_DIR = STUDIO_ROOT / "workers"
EPISODES_DIR = STUDIO_ROOT / "episodes"
EXPORTS_DIR = STUDIO_ROOT / "exports"
VENV_PYTHON = STUDIO_ROOT / ".venv" / "Scripts" / "python.exe"

T2I_WORKER = WORKERS_DIR / "t2i_worker.py"
I2V_WORKER = WORKERS_DIR / "i2v_worker.py"
TTS_WORKER = WORKERS_DIR / "tts_worker.py"

VRAM_SAFE_THRESHOLD_MB = 500.0

mcp = FastMCP("local-studio-orchestrator")
_pipeline_lock = asyncio.Lock()


def _find_ffmpeg_exe(name: str = "ffmpeg") -> str:
    """Locate ffmpeg/ffprobe even if PATH hasn't refreshed after winget install."""
    found = shutil.which(name)
    if found:
        return found
    winget_links = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
    if winget_links.exists():
        return str(winget_links)
    winget_pkgs = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget_pkgs.exists():
        for exe in winget_pkgs.rglob(f"{name}.exe"):
            return str(exe)
    raise FileNotFoundError(f"{name}.exe not found on PATH or in WinGet packages.")


def _get_vram_stats() -> dict[str, Any]:
    """Return GPU VRAM usage in MB using pynvml (or nvidia-smi fallback)."""
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            return {
                "gpu_name": name,
                "used_mb": round(mem.used / (1024 * 1024), 1),
                "free_mb": round(mem.free / (1024 * 1024), 1),
                "total_mb": round(mem.total / (1024 * 1024), 1),
            }
        except Exception:
            pass
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_name": parts[0],
        "used_mb": float(parts[1]),
        "free_mb": float(parts[2]),
        "total_mb": float(parts[3]),
    }


def _assert_vram_clean(stage: str) -> dict[str, Any]:
    """Verify GPU VRAM usage is strictly below 500 MB."""
    stats = _get_vram_stats()
    if stats["used_mb"] >= VRAM_SAFE_THRESHOLD_MB:
        raise RuntimeError(
            f"VRAM guard violation ({stage}): GPU VRAM used is {stats['used_mb']} MB "
            f"(>= {VRAM_SAFE_THRESHOLD_MB} MB threshold)."
        )
    return stats


def _run_worker(script: Path, args: list[str]) -> str:
    """Invoke a standalone worker script via subprocess.run() and return stdout."""
    if not script.exists():
        raise FileNotFoundError(f"Worker script not found: {script}")
    proc = subprocess.run(
        [str(VENV_PYTHON), str(script), *args],
        cwd=str(STUDIO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {script.name} failed (exit={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc.stdout.strip()


@mcp.tool()
async def get_system_health() -> dict[str, Any]:
    """Return GPU VRAM stats, system RAM, and worker readiness."""
    vram = _get_vram_stats()
    ram = psutil.virtual_memory()
    return {
        "vram": vram,
        "vram_safe": vram["used_mb"] < VRAM_SAFE_THRESHOLD_MB,
        "vram_threshold_mb": VRAM_SAFE_THRESHOLD_MB,
        "ram": {
            "used_gb": round(ram.used / (1024**3), 2),
            "available_gb": round(ram.available / (1024**3), 2),
            "total_gb": round(ram.total / (1024**3), 2),
            "percent": ram.percent,
        },
        "workers": {
            "t2i": T2I_WORKER.exists(),
            "i2v": I2V_WORKER.exists(),
            "tts": TTS_WORKER.exists(),
        },
    }


@mcp.tool()
async def generate_keyframes_batch(
    episode_id: str,
    shots: list[dict[str, Any]],
    manual_fallback: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    """Generate 9:16 photorealistic keyframes via Cloud T2I (or validate manual PNGs)."""
    async with _pipeline_lock:
        ep_dir = EPISODES_DIR / episode_id
        kf_dir = ep_dir / "keyframes_in"
        kf_dir.mkdir(parents=True, exist_ok=True)
        in_json = ep_dir / "t2i_input.json"
        out_json = ep_dir / "t2i_output.json"

        in_json.write_text(
            json.dumps(
                {
                    "episode_id": episode_id,
                    "shots": shots,
                    "output_dir": str(kf_dir),
                    "manual_fallback": manual_fallback,
                    "model": model,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        cmd_args = ["--input-json", str(in_json), "--output-json", str(out_json)]
        if manual_fallback:
            cmd_args.append("--manual-fallback")
        if model:
            cmd_args.extend(["--model", model])

        await asyncio.to_thread(_run_worker, T2I_WORKER, cmd_args)
        return json.loads(out_json.read_text(encoding="utf-8"))


@mcp.tool()
async def generate_i2v_batch(
    episode_id: str,
    shots: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run isolated local Wan 2.2 I2V batch on approved keyframes and return MP4 + QC PNGs."""
    async with _pipeline_lock:
        vram_before = _assert_vram_clean("before i2v_worker")

        ep_dir = EPISODES_DIR / episode_id
        ep_dir.mkdir(parents=True, exist_ok=True)
        in_json = ep_dir / "i2v_input.json"
        out_json = ep_dir / "i2v_output.json"

        in_json.write_text(
            json.dumps({"episode_id": episode_id, "shots": shots}, indent=2),
            encoding="utf-8",
        )

        await asyncio.to_thread(
            _run_worker,
            I2V_WORKER,
            ["--input-json", str(in_json), "--output-json", str(out_json)],
        )

        vram_after = _assert_vram_clean("after i2v_worker")
        data = json.loads(out_json.read_text(encoding="utf-8"))
        data["vram_before_mb"] = vram_before["used_mb"]
        data["vram_after_mb"] = vram_after["used_mb"]
        return data


@mcp.tool()
async def generate_narration_batch(
    episode_id: str,
    beats: list[dict[str, Any]],
    ref_audio_path: str | None = None,
    ref_text: str | None = None,
    backend: Literal["auto", "qwen3", "kokoro"] = "auto",
    mode: Literal["custom", "clone"] = "custom",
    speaker: str = "Ryan",
    voice: str = "af_heart",
) -> dict[str, Any]:
    """Run isolated native Windows Qwen3-TTS (or kokoro fallback) + faster-whisper word timings.

    Each beat dict may include {"shot_index": int, "text": str, "instruct": str}.
    """
    async with _pipeline_lock:
        vram_before = _assert_vram_clean("before tts_worker")

        ep_audio_dir = EPISODES_DIR / episode_id / "audio"
        ep_audio_dir.mkdir(parents=True, exist_ok=True)
        in_json = ep_audio_dir / "tts_input.json"
        out_json = ep_audio_dir / "tts_output.json"

        in_json.write_text(
            json.dumps(
                {
                    "episode_id": episode_id,
                    "beats": beats,
                    "ref_audio_path": ref_audio_path,
                    "ref_text": ref_text,
                    "backend": backend,
                    "mode": mode,
                    "speaker": speaker,
                    "voice": voice,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        await asyncio.to_thread(
            _run_worker,
            TTS_WORKER,
            [
                "--input-json", str(in_json),
                "--output-json", str(out_json),
                "--backend", backend,
                "--mode", mode,
                "--speaker", speaker,
            ],
        )

        vram_after = _assert_vram_clean("after tts_worker")
        data = json.loads(out_json.read_text(encoding="utf-8"))
        data["vram_before_mb"] = vram_before["used_mb"]
        data["vram_after_mb"] = vram_after["used_mb"]
        return data


def _probe_duration(ffmpeg_exe: str, media_path: Path) -> float:
    ffprobe_exe = str(Path(ffmpeg_exe).with_name("ffprobe.exe"))
    if not Path(ffprobe_exe).exists():
        ffprobe_exe = _find_ffmpeg_exe("ffprobe")
    out = subprocess.check_output(
        [
            ffprobe_exe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return float(out)


def _write_fcpxml(
    out_fcpxml: Path,
    episode_id: str,
    clip_durations: list[tuple[Path, float]],
    narration_wav: Path,
    narration_dur: float,
    bgm_path: Path | None,
) -> None:
    """Write a clean FCPXML 1.10 timeline for optional DaVinci Resolve import."""
    fps = 24
    fcpxml = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(fcpxml, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name="FFVideoFormat1080x1920p24",
        frameDuration=f"1/{fps}s",
        width="1080",
        height="1920",
    )

    asset_ids: list[str] = []
    for idx, (clip, dur) in enumerate(clip_durations):
        aid = f"a_clip_{idx}"
        asset_ids.append(aid)
        asset = ET.SubElement(
            resources,
            "asset",
            id=aid,
            name=clip.name,
            start="0s",
            duration=f"{dur:.3f}s",
            hasVideo="1",
            format="r1",
        )
        ET.SubElement(asset, "media-rep", kind="original-media", src=clip.resolve().as_uri())

    nar_asset = ET.SubElement(
        resources,
        "asset",
        id="a_narration",
        name=narration_wav.name,
        start="0s",
        duration=f"{narration_dur:.3f}s",
        hasAudio="1",
    )
    ET.SubElement(nar_asset, "media-rep", kind="original-media", src=narration_wav.resolve().as_uri())

    if bgm_path and bgm_path.exists():
        bgm_asset = ET.SubElement(
            resources,
            "asset",
            id="a_bgm",
            name=bgm_path.name,
            start="0s",
            duration=f"{narration_dur:.3f}s",
            hasAudio="1",
        )
        ET.SubElement(bgm_asset, "media-rep", kind="original-media", src=bgm_path.resolve().as_uri())

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", name=f"AI Studio - {episode_id}")
    project = ET.SubElement(event, "project", name=episode_id)
    sequence = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=f"{narration_dur:.3f}s",
    )
    spine = ET.SubElement(sequence, "spine")

    offset = 0.0
    for aid, (clip, dur) in zip(asset_ids, clip_durations):
        ET.SubElement(
            spine,
            "asset-clip",
            ref=aid,
            offset=f"{offset:.3f}s",
            name=clip.stem,
            duration=f"{dur:.3f}s",
            start="0s",
        )
        offset += dur

    ET.SubElement(
        spine,
        "asset-clip",
        ref="a_narration",
        lane="-1",
        offset="0s",
        name="Narration",
        duration=f"{narration_dur:.3f}s",
        start="0s",
    )
    if bgm_path and bgm_path.exists():
        ET.SubElement(
            spine,
            "asset-clip",
            ref="a_bgm",
            lane="-2",
            offset="0s",
            name="BGM",
            duration=f"{narration_dur:.3f}s",
            start="0s",
        )

    out_fcpxml.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(fcpxml)
    ET.indent(tree, space="  ")
    tree.write(str(out_fcpxml), encoding="utf-8", xml_declaration=True)


@mcp.tool()
async def assemble_short(
    episode_id: str,
    clip_paths: list[str],
    narration_wav: str,
    srt_path: str,
    bgm_path: str | None = None,
    style: Literal["cinematic", "horror", "news2050"] = "cinematic",
) -> dict[str, Any]:
    """Assemble 1080x1920 24fps MP4 with BGM ducking, burned captions, and .fcpxml export."""
    if not clip_paths:
        raise ValueError("clip_paths must contain at least one video clip.")

    ffmpeg = _find_ffmpeg_exe("ffmpeg")
    nar_path = Path(narration_wav)
    srt_file = Path(srt_path)
    if not nar_path.exists():
        raise FileNotFoundError(f"Narration WAV not found: {nar_path}")
    if not srt_file.exists():
        raise FileNotFoundError(f"SRT file not found: {srt_file}")

    nar_dur = _probe_duration(ffmpeg, nar_path)
    tts_out = EPISODES_DIR / episode_id / "audio" / "tts_output.json"
    fish_out = EPISODES_DIR / episode_id / "audio" / "fish_output.json"
    meta_out = tts_out if tts_out.exists() else fish_out
    if meta_out.exists():
        beat_durs = [float(b["duration_sec"]) for b in json.loads(meta_out.read_text(encoding="utf-8"))["beats"]]
    else:
        beat_durs = [nar_dur / len(clip_paths)] * len(clip_paths)

    if len(beat_durs) != len(clip_paths):
        beat_durs = [nar_dur / len(clip_paths)] * len(clip_paths)

    work_dir = EPISODES_DIR / episode_id / "build"
    work_dir.mkdir(parents=True, exist_ok=True)

    style_grade = {
        "cinematic": "eq=contrast=1.08:saturation=1.12",
        "horror": "eq=contrast=1.22:brightness=-0.05:saturation=0.72,vignette=PI/4",
        "news2050": "eq=contrast=1.12:saturation=1.20,drawbox=x=0:y=0:w=iw:h=90:color=0x0b1a2e@0.72:t=fill",
    }[style]

    norm_clips: list[Path] = []
    clip_durations: list[tuple[Path, float]] = []
    for idx, (cp_str, target_dur) in enumerate(zip(clip_paths, beat_durs)):
        cp = Path(cp_str)
        if not cp.exists():
            raise FileNotFoundError(f"Clip not found: {cp}")
        norm_mp4 = work_dir / f"norm_{idx:03d}.mp4"
        vf = (
            f"scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,fps=24,{style_grade},setsar=1"
        )
        clip_dur = max(_probe_duration(ffmpeg, Path(cp)), 0.1)
        stretch = target_dur / clip_dur
        # Time-stretch smoothly to match the audio beat + crop 4% off edges to remove the Nano Banana watermark
        vf_fixed = f"setpts={stretch:.4f}*PTS,fps=24,crop=iw*0.92:ih*0.92,{vf}"

        cmd = [
            ffmpeg, "-y",
            "-i", str(cp),
            "-t", f"{target_dur:.3f}",
            "-vf", vf_fixed,
            "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(norm_mp4),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        norm_clips.append(norm_mp4)
        clip_durations.append((cp, target_dur))

    concat_txt = work_dir / "concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in norm_clips),
        encoding="utf-8",
    )
    merged_video = work_dir / "merged_video.mp4"
    subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_txt),
            "-c", "copy",
            str(merged_video),
        ],
        check=True,
        capture_output=True,
    )

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    final_mp4 = EXPORTS_DIR / f"{episode_id}.mp4"
    fcpxml_path = EXPORTS_DIR / f"{episode_id}.fcpxml"

    srt_escaped = srt_file.resolve().as_posix().replace(":", r"\:")
    sub_style = "FontName=Arial,FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=3,Outline=2,Alignment=2,MarginV=220"
    if style == "news2050":
        sub_style = "FontName=Consolas,FontSize=17,PrimaryColour=&H0066F2FF,OutlineColour=&H00000000,BorderStyle=3,Outline=2,Alignment=2,MarginV=220"

    if bgm_path and Path(bgm_path).exists():
        filter_complex = (
            "[1:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[voice_sc][voice_mix];"
            "[2:a]aformat=sample_rates=48000:channel_layouts=stereo,volume=-18dB[bgm];"
            "[bgm][voice_sc]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=250[ducked];"
            "[voice_mix][ducked]amix=inputs=2:duration=first:dropout_transition=2[aout];"
            f"[0:v]subtitles='{srt_escaped}':force_style='{sub_style}'[vout]"
        )
        cmd = [
            ffmpeg, "-y",
            "-i", str(merged_video),
            "-i", str(nar_path),
            "-stream_loop", "-1", "-i", str(bgm_path),
            "-filter_complex", filter_complex,
            "-map", "[vout]", "-map", "[aout]",
            "-t", f"{nar_dur:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            str(final_mp4),
        ]
    else:
        cmd = [
            ffmpeg, "-y",
            "-i", str(merged_video),
            "-i", str(nar_path),
            "-vf", f"subtitles='{srt_escaped}':force_style='{sub_style}'",
            "-map", "0:v", "-map", "1:a",
            "-t", f"{nar_dur:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            str(final_mp4),
        ]
    subprocess.run(cmd, check=True, capture_output=True)

    _write_fcpxml(
        out_fcpxml=fcpxml_path,
        episode_id=episode_id,
        clip_durations=clip_durations,
        narration_wav=nar_path,
        narration_dur=nar_dur,
        bgm_path=Path(bgm_path) if bgm_path else None,
    )

    return {
        "episode_id": episode_id,
        "final_mp4": str(final_mp4),
        "fcpxml_path": str(fcpxml_path),
        "duration_sec": round(nar_dur, 3),
        "style": style,
        "resolution": "1080x1920",
        "fps": 24,
    }


if __name__ == "__main__":
    mcp.run()
