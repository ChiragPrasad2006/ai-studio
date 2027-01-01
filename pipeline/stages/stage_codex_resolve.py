"""Stage 5 editor. The historical module name is kept for existing callers."""

import json
import re
import shutil
from pathlib import Path
import time
import tomllib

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


FILL_CROP_FILTER = (
    "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
)
CAPTION_FILTER = (
    "subtitles=audio/words.srt:"
    "force_style='FontName=Arial,FontSize=19,Bold=1,Outline=2,MarginV=60,Alignment=2'"
)


def burn_captions(ctx, intermediate, target):
    ctx.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", intermediate,
         "-map", "0:v:0", "-map", "0:a:0", "-vf", CAPTION_FILTER,
         "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-movflags", "+faststart", target],
        cwd=ctx.folder,
    )


def assemble_fallback(ctx, ep, clips, work, target):
    # Same normalize/concatenate/mux assembly as the studio FFmpeg renderer.
    # Use the stage's measured scene durations and supervised subprocesses.
    elapsed = previous_frame = 0
    for index, (clip, scene) in enumerate(zip(clips, ep.scenes, strict=True)):
        elapsed += scene.duration_sec
        end_frame = round(elapsed * 24)
        frames = end_frame - previous_frame
        if frames <= 0:
            raise ValueError("A clip is shorter than one output frame")
        previous_frame = end_frame
        ctx.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", clip, "-an", "-vf",
             f"{FILL_CROP_FILTER},"
             "fps=24,setsar=1,eq=contrast=1.08:saturation=1.12,tpad=stop_mode=clone:stop_duration=0.1",
             "-frames:v", str(frames), "-c:v", "libx264", "-preset", "fast",
             "-pix_fmt", "yuv420p", work / f"clip{index}.mp4"]
        )
    concat = work / "clips.txt"
    concat.write_text(
        "".join(f"file clip{index}.mp4\n" for index in range(len(clips))), encoding="ascii",
    )
    ctx.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "concat", "-i", concat,
         "-i", ctx.folder / "audio/narration.wav", "-map", "0:v:0", "-map", "1:a:0",
         "-vf", CAPTION_FILTER, "-c:v", "libx264", "-preset", "fast", "-crf", "18",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", target],
        cwd=ctx.folder,
    )


def checked_path(folder, relative):
    path = folder / relative
    if Path(relative).is_absolute() or path.absolute() != path.resolve(strict=True):
        raise ValueError("Unsafe edit input")
    if not path.is_relative_to(folder) or not path.is_file() or not path.stat().st_size:
        raise ValueError("Missing edit input")
    return path


def primary_edit(ctx, ep, clips, work):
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
        "media": [[p.as_posix(), s.duration_sec] for p, s in zip(clips, ep.scenes, strict=True)],
        "narration": (ctx.folder / "audio/narration.wav").as_posix(),
        "blender_plates_by_shot": plates,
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
          "as a brief cutaway within its shot, preserving overall shot and narration duration.\n"
        + json.dumps(inputs)
        + "\nAt project_create pass the whole project_create object above including nested "
          "settings. Defaults are landscape and are invalid. Use project_get to verify the "
          "actual width=1080, height=1920 and fps=24/1 before importing. "
          "Scale-to-fill and center-crop every clip (such as 704x1280 Wan clips) to fill "
          "1080x1920 edge-to-edge (force_original_aspect_ratio=increase,crop=1080:1920); "
          "do not letterbox or pillarbox with black bars. "
          "Render and verify a clean cut before adding any caption overlays. "
          "Then use caption_edit for all these cues and export both editable files. "
          "The runner burns delivery captions separately.\n"
        + cues,
        encoding="utf-8",
    )
    if not use_helium:
        try:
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
    backend, editor_backend, failure = "kdenlive", "codex_astra", None
    try:
        if ctx.remaining() <= 120 and not smoke:
            raise TimeoutError("Time reserved for fallback")
        rendered, editor_backend = primary_edit(ctx, ep, clips, work)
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
        assemble_fallback(ctx, ep, clips, work, candidate)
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

