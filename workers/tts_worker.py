"""Standalone Native Windows TTS + Whisper Timing batch worker.

Supports:
  --backend auto|qwen3|kokoro
    - qwen3 (default): Launches workers/qwen3_tts_runner.py inside
      ComfyUI\\.venv\\Scripts\\python.exe as an isolated GPU
      subprocess (Qwen3-TTS-12Hz-1.7B-Base with a fixed voice anchor by default),
      so Windows guarantees 100% VRAM/RAM cleanup on exit.
    - kokoro: CPU-only kokoro-onnx (0 GB VRAM) fallback.

Concatenates beat WAVs with 120ms breath padding, runs faster-whisper (CPU
base.en) for word-level captions.srt + timings.json, and exits with 0 VRAM.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = STUDIO_ROOT / ".cache"
for _sub in ("hf", "torch", "pip", "uv", "tmp", "kokoro"):
    (CACHE_ROOT / _sub).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))
os.environ.setdefault("TMPDIR", str(CACHE_ROOT / "tmp"))
os.environ.setdefault("TEMP", str(CACHE_ROOT / "tmp"))
os.environ.setdefault("TMP", str(CACHE_ROOT / "tmp"))

import httpx
import numpy as np
import pynvml
from faster_whisper import WhisperModel
from pydub import AudioSegment

if __package__ in (None, ""):
    sys.path.insert(0, str(STUDIO_ROOT))

from workers.voice_audio import caption_years, polish_scene, pronounce_years, restore_caption_years, trim_speech

COMFY_PYTHON = STUDIO_ROOT / "ComfyUI" / ".venv" / "Scripts" / "python.exe"
QWEN3_RUNNER = STUDIO_ROOT / "workers" / "qwen3_tts_runner.py"
VRAM_THRESHOLD_MB = 500.0

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)
TAG_RE = re.compile(r"\[[^\]]+\]")


def get_vram_used_mb() -> float:
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return round(mem.used / (1024 * 1024), 1)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _ensure_kokoro_files() -> tuple[Path, Path]:
    """Download kokoro-onnx model and voice pack into .cache/kokoro if needed."""
    k_dir = CACHE_ROOT / "kokoro"
    model_path = k_dir / "kokoro-v1.0.onnx"
    voices_path = k_dir / "voices-v1.0.bin"

    for url, dest in ((KOKORO_MODEL_URL, model_path), (KOKORO_VOICES_URL, voices_path)):
        if dest.exists() and dest.stat().st_size > 1024:
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)
        tmp.replace(dest)
    return model_path, voices_path


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(samples, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _synthesize_qwen3(
    beats: list[dict[str, Any]],
    beats_dir: Path,
    ep_audio_dir: Path,
    mode: str,
    speaker: str,
    ref_audio_path: str | None,
    ref_text: str | None,
) -> dict[str, Any]:
    if not COMFY_PYTHON.exists():
        raise FileNotFoundError(f"ComfyUI CUDA Python not found: {COMFY_PYTHON}")

    runner_in = ep_audio_dir / "qwen3_in.json"
    runner_out = ep_audio_dir / "qwen3_out.json"
    runner_in.write_text(
        json.dumps(
            {
                "beats": beats,
                "beats_dir": str(beats_dir),
                "mode": mode,
                "speaker": speaker,
                "ref_audio_path": ref_audio_path,
                "ref_text": ref_text,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            str(COMFY_PYTHON),
            str(QWEN3_RUNNER),
            "--input-json", str(runner_in),
            "--output-json", str(runner_out),
            "--mode", mode,
            "--speaker", speaker,
        ],
        cwd=str(STUDIO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Qwen3-TTS runner failed (exit={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return json.loads(runner_out.read_text(encoding="utf-8"))


def _synthesize_kokoro(
    beats: list[dict[str, Any]],
    beats_dir: Path,
    voice: str = "af_heart",
    speed: float = 1.0,
) -> list[dict[str, Any]]:
    from kokoro_onnx import Kokoro

    model_path, voices_path = _ensure_kokoro_files()
    kokoro = Kokoro(str(model_path), str(voices_path))

    results: list[dict[str, Any]] = []
    for i, beat in enumerate(beats):
        idx = int(beat.get("shot_index", i))
        raw_text = str(beat["text"]).strip()
        clean_text = TAG_RE.sub("", raw_text).strip() or raw_text
        samples, sr = kokoro.create(pronounce_years(clean_text), voice=voice, speed=speed, lang="en-us")
        out_wav = beats_dir / f"beat_{idx:03d}.wav"
        _write_pcm16_wav(out_wav, samples, sr)
        results.append({"shot_index": idx, "text": raw_text, "wav_path": str(out_wav)})
    return results


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    minutes = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _run_faster_whisper_word_timings(
    wav_path: Path,
    srt_path: Path,
    timings_json_path: Path,
    model_size: str = "base.en",
    initial_prompt: str | None = None,
) -> dict[str, Any]:
    """Run faster-whisper on CPU to emit word-level .srt and .json timings."""
    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        download_root=str(CACHE_ROOT / "hf" / "whisper"),
    )
    transcribe_kwargs: dict[str, Any] = {"word_timestamps": True}
    if initial_prompt and initial_prompt.strip():
        transcribe_kwargs["initial_prompt"] = initial_prompt.strip()
    segments, info = model.transcribe(str(wav_path), **transcribe_kwargs)
    words: list[dict[str, Any]] = []
    year_patterns = caption_years(initial_prompt)
    srt_lines: list[str] = []
    cue_idx = 1

    for seg in segments:
        seg_words = restore_caption_years(
            [
                {
                    "word": w.word.strip(),
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "probability": round(float(w.probability), 3),
                }
                for w in (seg.words or [])
            ],
            year_patterns,
        )
        if not seg_words:
            caption_text = seg.text.strip()
            for pattern, digits in year_patterns:
                caption_text = pattern.sub(digits, caption_text)
            srt_lines.append(
                f"{cue_idx}\n"
                f"{_format_srt_timestamp(seg.start)} --> {_format_srt_timestamp(seg.end)}\n"
                f"{caption_text}\n"
            )
            cue_idx += 1
            continue

        words.extend(seg_words)
        group = []
        for idx, word in enumerate(seg_words):
            group.append(word)
            if len(group) >= 2 or word["word"].endswith((".", "!", "?", ",")) or idx == len(seg_words) - 1:
                start_ts = _format_srt_timestamp(group[0]["start"])
                end_ts = _format_srt_timestamp(group[-1]["end"])
                caption_text = " ".join(item["word"] for item in group)
                srt_lines.append(f"{cue_idx}\n{start_ts} --> {end_ts}\n{caption_text}\n")
                cue_idx += 1
                group = []

    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
    payload = {
        "language": info.language,
        "duration": round(float(info.duration), 3),
        "word_count": len(words),
        "words": words,
    }
    timings_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Native Windows TTS + Whisper timing worker")
    parser.add_argument("--input-json", required=True, help="Path to TTS batch input JSON")
    parser.add_argument("--output-json", required=True, help="Path to write TTS batch output JSON")
    parser.add_argument(
        "--backend",
        choices=["auto", "qwen3", "kokoro"],
        default="auto",
        help="TTS backend: qwen3 (GPU CustomVoice/Clone), kokoro (CPU 0GB VRAM), or auto (qwen3 -> kokoro)",
    )
    parser.add_argument("--mode", choices=["custom", "clone"], default="clone", help="Qwen3-TTS mode")
    parser.add_argument("--speaker", default="Ryan", help="Qwen3-TTS CustomVoice speaker")
    parser.add_argument("--voice", default="af_heart", help="Kokoro voice ID (default: af_heart)")
    parser.add_argument("--speed", type=float, default=1.0, help="Kokoro speaking speed")
    args = parser.parse_args()

    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    episode_id: str = payload["episode_id"]
    beats: list[dict[str, Any]] = payload["beats"]
    ref_audio_path: str | None = payload.get("ref_audio_path")
    ref_text: str | None = payload.get("ref_text")
    backend_req = str(payload.get("backend") or args.backend)
    mode = str(payload.get("mode") or args.mode)
    speaker = str(payload.get("speaker") or args.speaker)

    ep_audio_dir = STUDIO_ROOT / "episodes" / episode_id / "audio"
    beats_dir = ep_audio_dir / "beats"
    beats_dir.mkdir(parents=True, exist_ok=True)

    peak_vram_mb = 0.0
    elapsed_sec = 0.0
    active_backend = "kokoro"

    if backend_req in ("auto", "qwen3"):
        from pipeline.gpu_mutex import standalone_gpu

        try:
            with standalone_gpu():
                qwen_meta = _synthesize_qwen3(
                    beats=beats,
                    beats_dir=beats_dir,
                    ep_audio_dir=ep_audio_dir,
                    mode=mode,
                    speaker=speaker,
                    ref_audio_path=ref_audio_path,
                    ref_text=ref_text,
                )
            beat_items = qwen_meta["beats"]
            peak_vram_mb = float(qwen_meta.get("peak_vram_mb", 0.0))
            elapsed_sec = float(qwen_meta.get("elapsed_sec", 0.0))
            active_backend = "qwen3"
            if qwen_meta.get("warning"):
                print(f"WARNING: {qwen_meta['warning']}", file=sys.stderr)
        except Exception as exc:
            if backend_req == "qwen3" or mode == "clone":
                raise
            print(f"Qwen3-TTS failed ({exc}); falling back to kokoro CPU.", file=sys.stderr)
            beat_items = _synthesize_kokoro(
                beats,
                beats_dir,
                voice=str(payload.get("voice") or args.voice),
                speed=float(payload.get("speed") or args.speed),
            )
    else:
        beat_items = _synthesize_kokoro(
            beats,
            beats_dir,
            voice=str(payload.get("voice") or args.voice),
            speed=float(payload.get("speed") or args.speed),
        )

    combined = AudioSegment.empty()
    pad = AudioSegment.silent(duration=120)
    timeline_beats: list[dict[str, Any]] = []
    cursor_sec = 0.0

    for i, item in enumerate(beat_items):
        wav = Path(item["wav_path"])
        with wave.open(str(wav), "rb") as stream:
            rate = stream.getframerate()
        trim_speech(wav, rate)
        polish_scene(wav, wav, final=i == len(beat_items) - 1)
        seg = AudioSegment.from_wav(wav)
        dur_sec = len(seg) / 1000.0
        start_sec = cursor_sec
        combined += seg
        cursor_sec += dur_sec
        if i < len(beat_items) - 1:
            combined += pad
            cursor_sec += 0.12
        timeline_beats.append({
            **item,
            "start_sec": round(start_sec, 3),
            "end_sec": round(start_sec + dur_sec, 3),
            "duration_sec": round(dur_sec, 3),
        })

    narration_wav = ep_audio_dir / "narration.wav"
    combined.export(str(narration_wav), format="wav")

    srt_path = ep_audio_dir / "captions.srt"
    timings_json = ep_audio_dir / "timings.json"
    whisper_prompt = " ".join(TAG_RE.sub(" ", str(beat["text"])).strip() for beat in beats)
    whisper_info = _run_faster_whisper_word_timings(
        narration_wav, srt_path, timings_json, initial_prompt=whisper_prompt
    )

    # Wait briefly for Windows WDDM/CUDA to release VRAM back below 500 MB
    deadline = time.monotonic() + 10.0
    vram_after = get_vram_used_mb()
    while time.monotonic() < deadline and vram_after >= VRAM_THRESHOLD_MB:
        time.sleep(0.25)
        vram_after = get_vram_used_mb()

    out_payload = {
        "episode_id": episode_id,
        "backend": active_backend,
        "narration_wav": str(narration_wav),
        "srt_path": str(srt_path),
        "timings_json": str(timings_json),
        "total_duration_sec": round(len(combined) / 1000.0, 3),
        "word_count": whisper_info["word_count"],
        "peak_vram_mb": peak_vram_mb,
        "tts_elapsed_sec": elapsed_sec,
        "vram_after_mb": vram_after,
        "beats": timeline_beats,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "ok",
        "backend": active_backend,
        "total_duration_sec": out_payload["total_duration_sec"],
        "peak_vram_mb": peak_vram_mb,
        "tts_elapsed_sec": elapsed_sec,
        "vram_after_mb": vram_after,
    }))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
