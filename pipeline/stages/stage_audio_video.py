"""Audio-first rendering with the studio's existing TTS and Wan 2.2 workers."""

import hashlib
import json
import math
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

import httpx
import psutil

from pipeline.runtime import save


def media_folder(ctx, name):
    folder = ctx.folder / name
    folder.mkdir(exist_ok=True)
    if folder.resolve() != ctx.folder.resolve() / name:
        raise ValueError("Unexpected media directory")
    return folder


def probe(ctx, path, kind):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing media file {path.name}")
    data = json.loads(
        ctx.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            timeout=60,
        )
    )
    stream = next((s for s in data["streams"] if s["codec_type"] == kind), None)
    if not stream or not stream.get("codec_name"):
        raise ValueError(f"Missing {kind} stream in {path.name}")
    duration = float(stream.get("duration") or data["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid duration in {path.name}")
    if kind == "video" and (
        stream["height"] <= stream["width"] or int(stream["nb_frames"]) < 2
    ):
        raise ValueError(f"Invalid vertical video in {path.name}")
    return duration


def audio(ctx, ep):
    folder = media_folder(ctx, "audio")
    with tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        lines = {s.idx: s.voice_line for s in ep.scenes}
        (work / "input.json").write_text(json.dumps(lines), encoding="utf-8")
        ctx.gpu.wait_free()
        ctx.run(
            [sys.executable, "-m", "pipeline.stages.media_audio", str(work)],
            cwd=ctx.root,
        )
        ctx.gpu.wait_free()
        durations = {}
        for scene in ep.scenes:
            name = f"s{scene.idx:03d}.wav"
            durations[scene.idx] = probe(ctx, work / name, "audio")
        total = probe(ctx, work / "narration.wav", "audio")
        if abs(total - sum(durations.values())) > 0.001:
            raise ValueError("Narration and scene durations disagree")
        if not (work / "words.srt").read_text(encoding="utf-8").strip():
            raise ValueError("Empty narration captions")
        for scene in ep.scenes:
            ctx.check()
            name = f"s{scene.idx:03d}.wav"
            (work / name).replace(folder / name)
            scene.audio_path = f"audio/{name}"
            scene.duration_sec = durations[scene.idx]
        for name in ("narration.wav", "timings.json", "words.srt"):
            ctx.check()
            (work / name).replace(folder / name)
        ep.captions_srt = "audio/words.srt"


def workflow_for(template, scene, image):
    from workers.i2v_worker import _inject_workflow

    duration = scene.duration_sec
    # Wan decodes 4n + 1 frames. Set playback rate from the exact narration length.
    frames = max(5, 1 + 4 * math.ceil((duration * 24 - 1) / 4))
    workflow = _inject_workflow(
        template, scene.motion_prompt, 42 + scene.idx, frames, image
    )
    workflow["10"]["inputs"]["fps"] = round(frames / duration, 3)
    save_video = workflow["11"]["inputs"]
    save_video["filename_prefix"] = f"s{scene.idx:03d}"
    # ComfyUI nests the codec selector under the active container format.
    if "codec" in save_video:
        save_video["format.codec"] = save_video.pop("codec")
    return workflow


def wait_for_server(ctx, proc, port):
    until = time.monotonic() + 120
    while time.monotonic() < until:
        ctx.check()
        if not proc.is_alive():
            raise RuntimeError("ComfyUI exited during startup")
        # The venv launcher may own a child Python process that binds the socket.
        owned = {
            proc.pid,
            *(p.pid for p in psutil.Process(proc.pid).children(recursive=True)),
        }
        for conn in psutil.net_connections(kind="tcp"):
            if conn.status == psutil.CONN_LISTEN and conn.laddr.port == port:
                if conn.pid not in owned or conn.laddr.ip != "127.0.0.1":
                    raise RuntimeError("ComfyUI port is owned by another process")
                return
        time.sleep(min(0.25, ctx.remaining()))
    raise RuntimeError("ComfyUI startup timed out")


def render(ctx, client, proc, workflow):
    ctx.check()
    result = client.post("/prompt", json={"prompt": workflow})
    result.raise_for_status()
    prompt_id = result.json()["prompt_id"]
    while True:
        ctx.check()
        if not proc.is_alive():
            raise RuntimeError("ComfyUI exited before completing Wan")
        response = client.get(f"/history/{prompt_id}")
        response.raise_for_status()
        record = response.json().get(prompt_id)
        if record:
            if record["status"]["status_str"] != "success":
                raise RuntimeError("Wan workflow failed")
            return
        time.sleep(min(0.5, ctx.remaining()))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def reusable(ctx, output, fingerprint, duration):
    marker = output.with_suffix(".json")
    if (
        output.is_symlink()
        or marker.is_symlink()
        or not output.is_file()
        or not marker.is_file()
    ):
        return False
    try:
        checkpoint = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if checkpoint != {"input": fingerprint, "clip": digest(output)}:
        return False
    return abs(probe(ctx, output, "video") - duration) <= 0.001


def video(ctx, ep):
    comfy = ctx.root / "ComfyUI"
    clips = media_folder(ctx, "clips")
    template = json.loads(
        (ctx.root / "workflows/wan22_i2v_api.json").read_text(encoding="utf-8")
    )
    with tempfile.TemporaryDirectory(dir=clips, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        inputs, outputs = work / "input", work / "output"
        inputs.mkdir()
        outputs.mkdir()
        jobs = []
        for scene in ep.scenes:
            ctx.check()
            audio_path = ctx.folder / f"audio/s{scene.idx:03d}.wav"
            if (
                ctx.folder / scene.audio_path != audio_path
                or audio_path.resolve()
                != ctx.folder.resolve() / "audio" / audio_path.name
            ):
                raise ValueError("Unexpected scene audio")
            duration = probe(ctx, audio_path, "audio")
            if abs(duration - scene.duration_sec) > 0.001:
                raise ValueError("Scene audio changed after synthesis")
            source = ctx.folder / scene.keyframe_path
            if (
                source.resolve()
                != ctx.folder.resolve() / f"assets/keyframe_{scene.idx:03d}.png"
            ):
                raise ValueError("Unexpected scene keyframe")
            image = f"s{scene.idx:03d}.png"
            workflow = workflow_for(template, scene, image)
            fingerprint = hashlib.sha256(
                json.dumps(
                    [workflow, digest(source), duration], sort_keys=True
                ).encode()
            ).hexdigest()
            output = clips / f"s{scene.idx:03d}.mp4"
            if reusable(ctx, output, fingerprint, duration):
                scene.clip_path = f"clips/{output.name}"
                continue
            shutil.copyfile(source, inputs / image)
            jobs.append((scene, workflow, output, fingerprint))
        if not jobs:
            return
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        argv = [
            str(comfy / ".venv/Scripts/python.exe"),
            "main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            str(port),
            "--lowvram",
            "--disable-auto-launch",
            "--offline",
            "--disable-all-custom-nodes",
            "--disable-metadata",
            "--input-directory",
            str(inputs),
            "--output-directory",
            str(outputs),
            "--temp-directory",
            str(work / "temp"),
        ]
        ctx.gpu.wait_free()
        with ctx.process(argv, cwd=comfy) as proc:
            wait_for_server(ctx, proc, port)
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=10
            ) as client:
                for scene, workflow, output, fingerprint in jobs:
                    render(ctx, client, proc, workflow)
                    paths = list(outputs.glob(f"s{scene.idx:03d}_*.mp4"))
                    if (
                        len(paths) != 1
                        or abs(probe(ctx, paths[0], "video") - scene.duration_sec)
                        > 0.001
                    ):
                        raise ValueError(f"Wan duration mismatch for scene {scene.idx}")
                    ctx.check()
                    paths[0].replace(output)
                    save(
                        output.with_suffix(".json"),
                        {"input": fingerprint, "clip": digest(output)},
                    )
                    scene.clip_path = f"clips/{output.name}"
        ctx.gpu.wait_free()
