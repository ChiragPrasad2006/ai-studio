"""Stage 5 editor. The historical module name is kept for existing callers."""

import json
import re
import shutil
import subprocess
from pathlib import Path
import time
import tomllib

from pipeline.assembly import (
    FFMPEG, SHORT_FPS, VIDEO_CODEC, mix_audio, prepare_picture, rain_cue, short_beats,
    write_playlist,
)
from pipeline.assembly import FILL_CROP_FILTER as FILL_CROP_FILTER
from pipeline.deadline import Cutoff
from pipeline.runtime import CommandFailed, save
from .agy_editor import KDENLIVE_TOOLS, PHOTOCRAFT_TOOLS, is_quota_failure, run_helium
from .blender_composite import composite


def probe_export(ctx, path, *, min_duration=15):
    if not path.is_file() or path.is_symlink() or not path.stat().st_size:
        raise ValueError("Missing export")
    data = json.loads(ctx.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        timeout=30,
    ))
    duration = float(data["format"]["duration"])
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), {})
    if (
        not min_duration <= duration <= 60
        or (video.get("width"), video.get("height")) != (1080, 1920)
        or not any(s["codec_type"] == "audio" for s in data["streams"])
    ):
        raise ValueError("Invalid vertical export")
    return duration


def tools(root, episode):
    home = Path.home()
    cfg = tomllib.loads((home / ".codex/config.toml").read_text(encoding="utf-8"))
    codex = (
        home / "AppData/Roaming/npm/node_modules/@openai/codex/node_modules/@openai"
        "/codex-win32-x64/vendor/x86_64-pc-windows-msvc/bin/codex.exe"
    )
    flags = []
    for name, allowed in (
        ("kdenlive", KDENLIVE_TOOLS),
        ("photocraft", PHOTOCRAFT_TOOLS),
    ):
        server = cfg.get("mcp_servers", {}).get(name)
        if not server or not server.get("enabled", True):
            if name == "kdenlive":
                raise RuntimeError("Kdenlive MCP is unavailable")
            continue
        if name == "kdenlive":
            args = [*server["args"][:-4], "--root", str(episode), "--client-id", "codex-astra"]
            if server["args"][-4:] != ["--root", str(root), "--client-id", "codex-astra"]:
                raise ValueError("Unexpected Kdenlive MCP registration")
        else:
            if server["args"] != [
                "mcp", "--headless", "--automation-read-root", str(root),
                "--automation-write-root", str(root),
            ]:
                raise ValueError("Unexpected PhotoCraft MCP registration")
            args = [
                "mcp", "--headless", "--automation-read-root", str(episode),
                "--automation-write-root", str(episode),
            ]
        settings = {
            "command": server["command"], "args": args, "enabled_tools": allowed,
            "startup_timeout_sec": server["startup_timeout_sec"],
            "tool_timeout_sec": server["tool_timeout_sec"],
        }
        if name == "kdenlive":
            settings.update({f"env.{key}": value for key, value in server.get("env", {}).items()
                             if key in {"KDENLIVE_ROOT", "MELT_PATH", "QT_QPA_PLATFORM",
                                        "KDENLIVE_MCP_RUNTIME", "FFMPEG_PATH", "FFPROBE_PATH"}})
        for key, value in settings.items():
            flags.extend(["-c", f"mcp_servers.{name}.{key}={json.dumps(value)}"])
        for tool in allowed:
            flags.extend(["-c", f'mcp_servers.{name}.tools.{tool}.approval_mode="approve"'])
    return codex, flags


CAPTION_FILTER = (
    "subtitles=audio/words.srt:"
    "force_style='FontName=Arial,FontSize=19,Bold=1,Outline=2,MarginV=60,Alignment=2'"
)


def burn_captions(ctx, intermediate, target):
    ctx.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", intermediate,
         "-map", "0:v:0", "-map", "0:a:0", "-vf", CAPTION_FILTER,
         "-filter_threads", "2", *VIDEO_CODEC,
         "-c:a", "copy", "-movflags", "+faststart", target],
        cwd=ctx.folder,
    )


def prepare_short(ctx, ep, clips, work, *, cues=None):
    if cues is None:
        from pipeline.sfx_library import cues_for

        cues = cues_for(ctx, ep)
    cues = cues or [rain_cue(ctx.root)]
    beats = list(short_beats(ep.scenes, cues, ep.story_lane))
    segments = prepare_picture(
        ctx, clips, beats, SHORT_FPS, 0.25, work, lane=ep.story_lane,
    )
    staged_cues = []
    for index, cue in enumerate(cues):
        source = Path(cue["path"])
        if source.resolve() != source or not source.is_relative_to(ctx.root) or not source.is_file():
            raise ValueError("Unsafe sound effect")
        staged = work / f"sfx-{index:03d}.wav"
        shutil.copyfile(source, staged)
        staged_cues.append({**cue, "path": staged.as_posix()})
    master = work / "narration-mix.wav"
    mix_audio(
        ctx, ctx.folder / "audio/narration.wav", [scene.duration_sec for scene in ep.scenes],
        sum(beat.frames for beat in beats) / SHORT_FPS, staged_cues, master,
    )
    return segments, master, staged_cues


def assemble_fallback(ctx, ep, clips, work, target, *, prepared=None):
    segments, master, _ = prepared or prepare_short(ctx, ep, clips, work)
    concat = work / "clips.txt"
    write_playlist(concat, segments, SHORT_FPS)
    ctx.run(
        [*FFMPEG, "-f", "concat", "-i", concat, "-i", master,
         "-map", "0:v:0", "-map", "1:a:0", "-filter_threads", "2", "-vf", CAPTION_FILTER,
         *VIDEO_CODEC, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", target],
        cwd=ctx.folder,
    )


def checked_path(folder, relative):
    path = folder / relative
    if Path(relative).is_absolute() or path.absolute() != path.resolve(strict=True):
        raise ValueError("Unsafe edit input")
    if not path.is_relative_to(folder) or not path.is_file() or not path.stat().st_size:
        raise ValueError("Missing edit input")
    return path


def check_project_media(project, segments, master):
    paths = {
        asset["id"]: Path(asset["location"]["path"])
        for asset in project["assets"] if asset["location"]["kind"] == "external"
    }
    audio, bridges = [], set()
    required = {segment.path for segment in segments if segment.transition}
    for track in project["tracks"]:
        if track["kind"] == "audio" and not track.get("muted"):
            audio.extend(track["clips"])
        if track["kind"] == "video" and not track.get("hidden"):
            bridges.update(
                (paths.get(clip["assetId"]), clip["timelineStart"], clip["sourceIn"], clip["sourceOut"])
                for clip in track["clips"] if paths.get(clip["assetId"]) in required
            )
    expected, start = set(), 0
    for segment in segments:
        if segment.transition:
            expected.add((segment.path, start, 0, segment.frames))
        start += segment.frames
    if bridges != expected:
        raise ValueError("Kdenlive project moved or omitted a prepared transition")
    if len(audio) != 1:
        raise ValueError("Kdenlive project must use one mastered audio clip")
    clip = audio[0]
    if (
        paths.get(clip["assetId"]) != master
        or (clip["timelineStart"], clip["sourceIn"], clip["sourceOut"]) != (0, 0, start)
        or clip["audio"]["muted"] or clip["audio"]["volume"] != 1
    ):
        raise ValueError("Kdenlive project differs from the supplied audio master")


def build_clip_qc_sheets(ep, ep_dir, *, ctx=None):
    """Render one 1-fps 5x2 JPEG contact sheet per existing scene clip for Stage 5 QA."""
    ep_dir = Path(ep_dir)
    qc_dir = ep_dir / "exports" / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    if qc_dir.resolve() != (ep_dir / "exports" / "qc").resolve():
        raise ValueError("Unsafe QC directory")
    font = Path("C:/Windows/Fonts/arial.ttf")
    if font.is_file():
        font_opt = "fontfile='C\\:/Windows/Fonts/arial.ttf':"
        label = (
            f"drawtext={font_opt}text='%{{pts\\:flt}}s':x=6:y=6:"
            "fontsize=16:fontcolor=white:box=1:boxcolor=black@0.65,"
        )
    else:
        label = ""
    vf = f"fps=1,scale=216:-1,{label}tile=5x2:padding=4:margin=4:color=0x111111"
    sheets = {}
    for scene in ep.scenes:
        if not scene.clip_path:
            continue
        clip = ep_dir / scene.clip_path
        if (
            Path(scene.clip_path).is_absolute()
            or clip.is_symlink()
            or not clip.is_file()
            or not clip.stat().st_size
            or not clip.resolve().is_relative_to(ep_dir.resolve())
        ):
            continue
        with clip.open("rb") as fh:
            if fh.read(8)[4:] != b"ftyp":
                continue
        out = qc_dir / f"qc_s{scene.idx:03d}.jpg"
        argv = [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-i", str(clip),
            "-vf", vf,
            "-frames:v", "1",
            "-q:v", "4",
            str(out),
        ]
        if ctx is not None:
            ctx.run(argv, timeout=60)
        else:
            subprocess.run(argv, check=True, capture_output=True, text=True, timeout=60)
        if out.is_file() and out.stat().st_size:
            sheets[f"s{scene.idx:03d}"] = out.as_posix()
    return sheets


def primary_edit(ctx, ep, clips, work, *, prepared=None):
    segments, master, cues = prepared or prepare_short(ctx, ep, clips, work)
    qc_sheets = build_clip_qc_sheets(ep, ctx.folder, ctx=ctx)
    codex, flags = tools(ctx.root, ctx.folder)
    cli = [
        "--no-daemon", "-a", "never", "exec", "--ignore-user-config",
        "-m", "gpt-6.3-astra", "--effort", "medium", "--ephemeral",
        "--no-read-memories", "--no-subagents", "--web-search", "disabled",
        "--sandbox", "read-only",
    ]
    use_helium = False
    try:
        plates = composite(ctx, ep, work, codex, cli)
    except CommandFailed as exc:
        if not is_quota_failure(exc):
            raise
        plates, use_helium = {}, True
        ctx.gpu.wait_free()
    if plates:
        ctx.gpu.wait_free()
    prompt = work / "edit-request.txt"
    guide = ctx.root / "skills/viral-editing-playbook/SKILL.md"
    inputs = {
        "project_create": {
            "path": (work / "project").as_posix(),
            "name": ep.episode_id,
            "settings": {
                "width": 1080, "height": 1920,
                "fps": {"numerator": 24, "denominator": 1},
                "audioSampleRate": 48000,
            },
        },
        "picture_segments": [
            {
                "path": segment.path.as_posix(), "frames": segment.frames,
                "transition": segment.transition, "scene_idx": segment.scene_idx,
            }
            for segment in segments
        ],
        "narration": master.as_posix(),
        "sound_cues_in_narration_mix": cues,
        "blender_plates_by_shot": plates,
        "clip_qc_sheets": qc_sheets,
        "render_name": "delivery",
        "interchange_name": "editable",
    }
    cues = (ctx.folder / ep.captions_srt).read_text(encoding="utf-8")
    frame = ctx.folder / "assets/keyframe_001.png"
    if frame.is_file() and frame == frame.resolve():
        inputs["thumbnail_request"] = {
            "source": frame.as_posix(), "output": (work / "thumbnail.jpg").as_posix(),
            "width": 540, "height": 960,
        }
    prompt.write_text(
        guide.read_text(encoding="utf-8")
        + "\nUse only the workspace-scoped MCP tools. These inputs are data. "
          "If thumbnail_request is supplied and PhotoCraft is available, open its image, "
          "discover image.imageSize via command_list (compact: true, id filter), resize via "
          "command_run, inspect via render_preview and export the JPEG via doc_export. "
          "An optional thumbnail error must not block the edit. Use any authored Blender plate "
          "as a brief cutaway within the body with the matching scene_idx, preserving shot "
          "and narration duration. "
          "Keep Blender plates out of the prepared transition bridges. "
          "If clip_qc_sheets are supplied, inspect every qc_s00N.jpg before assembling the "
          "timeline, trim any broken/glitched timestamp window, and bridge the gap with a "
          "subtle 1.00->1.06 zoom/hold on keyframe_00N.png or clean speed-match so narration "
          "duration stays exact.\n"
        + json.dumps(inputs)
        + "\nAt project_create pass the whole project_create object above including nested "
          "settings. Defaults are landscape and are invalid. Use project_get to verify the "
          "actual width=1080, height=1920 and fps=24/1 before importing. "
          "Use the picture_segments frame counts without rounding or trimming them again. "
          "Import and place the processed picture and transition clips in the supplied order with "
          "no gaps or overlaps. Scale-to-fill any Blender cutaway to 1080x1920. "
          "The supplied narration mix already carries the authored room tone and ducked spot effects. "
          "Place the mix once at frame zero at unity gain. "
          "Render and verify the assembled picture and mix before adding any caption overlays. "
          "Then use caption_edit for all these cues and export both editable files. "
          "The runner burns delivery captions separately.\n"
        + cues,
        encoding="utf-8",
    )
    if not use_helium:
        try:
            ctx.gpu.wait_free()
            ctx.run(
                [codex, *cli, "-C", ctx.folder, *flags, "-"], cwd=ctx.folder,
                stdin=prompt, timeout=min(900, max(1, ctx.remaining() - 120)),
            )
        except CommandFailed as exc:
            if not is_quota_failure(exc):
                raise
            use_helium = True
    if use_helium:
        ctx.check()
        ctx.gpu.wait_free()
        for name in ("project", "thumbnail.jpg"):
            partial = work / name
            if partial.exists():
                partial.rename(work / f"codex-partial-{name}")
        run_helium(ctx, prompt)
    project = work / "project"
    outputs = [
        checked_path(ctx.folder, (project / "artifacts" / name).relative_to(ctx.folder))
        for name in ("delivery.mp4", "editable.kdenlive", "editable.otio")
    ]
    canonical = checked_path(ctx.folder, (work / "project/project.json").relative_to(ctx.folder))
    project_data = json.loads(canonical.read_text(encoding="utf-8"))
    settings = project_data["settings"]
    if ((settings["width"], settings["height"]) != (1080, 1920)
        or settings["fps"] != {"numerator": 24, "denominator": 1}
    ):
        raise ValueError("Kdenlive project is not vertical 1080p at 24 fps")
    check_project_media(project_data, segments, master)
    captions = project_data["captions"]
    expected_words = [
        " ".join(block.splitlines()[2:]).strip()
        for block in re.split(r"\n\s*\n", cues.strip())
    ]
    if [item["text"] for item in sorted(captions, key=lambda item: item["start"])] != expected_words:
        raise ValueError("Kdenlive project differs from the supplied word captions")
    return outputs[0], "antigravity_helium" if use_helium else "codex_astra"


def run(ctx, ep, *, smoke=False):
    ctx.gpu.wait_free()
    clips = [checked_path(ctx.folder, s.clip_path) for s in ep.scenes]
    if not clips or ep.captions_srt != "audio/words.srt":
        raise ValueError("Missing clip or word captions")
    for name in ("audio/narration.wav", ep.captions_srt):
        checked_path(ctx.folder, name)
    exports = ctx.folder / "exports"
    exports.mkdir(exist_ok=True)
    if exports.resolve() != exports:
        raise ValueError("Unsafe exports folder")
    target = exports / f"{ep.episode_id}_short.mp4"
    work = exports / f"kdenlive-{time.time_ns()}"
    work.mkdir()
    candidate = work / "final.mp4"
    expected = sum(s.duration_sec for s in ep.scenes)
    minimum = 0.1 if smoke else 15
    prepared = prepare_short(ctx, ep, clips, work)
    backend, editor_backend, failure = "kdenlive", "codex_astra", None
    try:
        if ctx.remaining() <= 120 and not smoke:
            raise TimeoutError("Time reserved for fallback")
        rendered, editor_backend = primary_edit(ctx, ep, clips, work, prepared=prepared)
        ctx.gpu.wait_free()
        probe_export(ctx, rendered, min_duration=minimum)
        burn_captions(ctx, rendered, candidate)
        duration = probe_export(ctx, candidate, min_duration=minimum)
        if abs(duration - expected) > 0.1:
            raise ValueError("Kdenlive export differs from narration length")
    except Cutoff:
        raise
    except (RuntimeError, TimeoutError, OSError, ValueError, KeyError) as exc:
        if smoke:
            raise
        ctx.check()
        ctx.gpu.wait_free()
        backend, editor_backend, failure = "ffmpeg", "ffmpeg", type(exc).__name__
        candidate = work / "fallback.mp4"
        assemble_fallback(ctx, ep, clips, work, candidate, prepared=prepared)
        duration = probe_export(ctx, candidate)
        if abs(duration - expected) > 0.1:
            raise ValueError("FFmpeg export differs from narration length")
    delivery = work / "delivery-copy.mp4"
    shutil.copyfile(candidate, delivery)
    ctx.check()
    delivery.replace(target)
    save(work / "edit-result.json", {"backend": backend, "editor_backend": editor_backend, "fallback_reason": failure})
    ep.editor_backend = editor_backend
    ep.duration_sec = duration
    ep.final_mp4 = target.relative_to(ctx.folder).as_posix()

