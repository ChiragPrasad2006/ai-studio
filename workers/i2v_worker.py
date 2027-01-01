"""Standalone Local Wan 2.2 I2V batch worker (subprocess-isolated ComfyUI).

Lifecycle:
1. Verify GPU VRAM < 500 MB via pynvml.
2. Spawn ComfyUI (ComfyUI\\.venv\\Scripts\\python.exe main.py
   --listen 127.0.0.1 --port 8188 --lowvram) as a managed child process.
3. Wait for port 8188, run all keyframes in the batch JSON through
   workflows\\wan22_i2v_api.json.
4. Extract first/middle/last QC PNG frames for each generated MP4 clip.
5. Terminate the ComfyUI process tree in a finally: block so VRAM and RAM
   return to 0 immediately on exit.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(STUDIO_ROOT))
CACHE_ROOT = STUDIO_ROOT / ".cache"
for _sub in ("hf", "torch", "pip", "uv", "tmp"):
    (CACHE_ROOT / _sub).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))
os.environ.setdefault("TMPDIR", str(CACHE_ROOT / "tmp"))
os.environ.setdefault("TEMP", str(CACHE_ROOT / "tmp"))
os.environ.setdefault("TMP", str(CACHE_ROOT / "tmp"))

import cv2
import httpx
import psutil
import pynvml
import websockets

COMFY_DIR = STUDIO_ROOT / "ComfyUI"
COMFY_PYTHON = COMFY_DIR / ".venv" / "Scripts" / "python.exe"
WORKFLOW_PATH = STUDIO_ROOT / "workflows" / "wan22_i2v_api.json"
COMFY_HOST = "127.0.0.1"
COMFY_PORT = 8188
COMFY_URL = f"http://{COMFY_HOST}:{COMFY_PORT}"
COMFY_WS_URL = f"ws://{COMFY_HOST}:{COMFY_PORT}"
VRAM_THRESHOLD_MB = 500.0


def get_vram_used_mb() -> float:
    """Return current GPU 0 VRAM used in MB via pynvml."""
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


def _kill_process_tree(pid: int) -> None:
    """Terminate a process and all its descendants cleanly on Windows."""
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        parent.terminate()
        _, alive = psutil.wait_procs([*children, parent], timeout=8.0)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        pass
    except Exception:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            check=False,
        )


def _inject_workflow(
    workflow: dict[str, Any],
    prompt: str,
    seed: int,
    frames: int,
    ref_image_name: str,
    steps: int = 26,
    cfg: float = 5.0,
    shift: float = 8.0,
    negative_prompt: str | None = None,
) -> dict[str, Any]:
    wf = json.loads(json.dumps(workflow))
    for _nid, node in wf.items():
        if not isinstance(node, dict):
            continue
        cls_type = str(node.get("class_type", ""))
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue

        if "TextEncode" in cls_type and "text" in inputs:
            title = str(node.get("_meta", {}).get("title", "")).lower()
            if "negative" in title:
                if negative_prompt:
                    # Preserve the workflow's face/identity exclusions for custom shots.
                    inputs["text"] = f"{inputs['text']}, {negative_prompt}"
            else:
                inputs["text"] = prompt

        if cls_type == "ModelSamplingSD3" and "shift" in inputs:
            inputs["shift"] = shift

        if cls_type == "KSampler":
            inputs["seed"] = seed
            inputs["steps"] = steps
            inputs["cfg"] = cfg
        elif "seed" in inputs:
            inputs["seed"] = seed
        if "noise_seed" in inputs:
            inputs["noise_seed"] = seed

        if "length" in inputs and isinstance(inputs["length"], int):
            inputs["length"] = frames

        if cls_type == "LoadImage" and "image" in inputs:
            inputs["image"] = ref_image_name

    return wf


def _extract_qc_keyframes(video_path: Path, out_dir: Path, shot_index: int) -> list[str]:
    """Extract first, middle, and last PNG keyframes for visual QC."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for QC extraction: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = [0, max(0, total_frames // 2), max(0, total_frames - 1)]
    labels = ["first", "middle", "last"]
    saved: list[str] = []

    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, label in zip(indices, labels):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            out_png = out_dir / f"shot_{shot_index:03d}_{label}.png"
            cv2.imwrite(str(out_png), frame)
            saved.append(str(out_png))
    cap.release()
    return saved


async def _wait_for_comfyui(proc: subprocess.Popen[bytes], timeout_sec: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_sec
    async with httpx.AsyncClient(timeout=3.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"ComfyUI exited prematurely with code {proc.returncode}")
            try:
                resp = await client.get(f"{COMFY_URL}/system_stats")
                if resp.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1.0)
    raise TimeoutError(f"ComfyUI did not respond on {COMFY_URL} within {timeout_sec}s")


async def _run_batch(payload: dict[str, Any]) -> dict[str, Any]:
    episode_id: str = payload["episode_id"]
    shots: list[dict[str, Any]] = payload["shots"]
    workflow_template = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))

    clips_dir = STUDIO_ROOT / "episodes" / episode_id / "clips"
    qc_dir = STUDIO_ROOT / "episodes" / episode_id / "keyframes"
    keyframes_in_dir = STUDIO_ROOT / "episodes" / episode_id / "keyframes_in"
    clips_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)

    vram_before = get_vram_used_mb()
    if vram_before >= VRAM_THRESHOLD_MB:
        raise RuntimeError(
            f"VRAM guard failed before ComfyUI start: {vram_before} MB >= {VRAM_THRESHOLD_MB} MB"
        )

    if not COMFY_PYTHON.exists():
        raise FileNotFoundError(f"ComfyUI Python not found: {COMFY_PYTHON}")

    env = os.environ.copy()
    env.update({
        "HF_HOME": str(CACHE_ROOT / "hf"),
        "TORCH_HOME": str(CACHE_ROOT / "torch"),
        "TMPDIR": str(CACHE_ROOT / "tmp"),
        "TEMP": str(CACHE_ROOT / "tmp"),
        "TMP": str(CACHE_ROOT / "tmp"),
    })

    log_path = CACHE_ROOT / "tmp" / f"comfyui_{episode_id}.log"
    log_file = log_path.open("wb")
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    proc = subprocess.Popen(
        [
            str(COMFY_PYTHON),
            "main.py",
            "--listen",
            COMFY_HOST,
            "--port",
            str(COMFY_PORT),
            "--lowvram",
        ],
        cwd=str(COMFY_DIR),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )

    results: list[dict[str, Any]] = []
    try:
        await _wait_for_comfyui(proc)

        async with httpx.AsyncClient(timeout=60.0) as client:
            for i, shot in enumerate(shots):
                shot_idx = int(shot.get("shot_index", i))
                prompt = str(shot["prompt"]).strip()
                frames = int(shot.get("frames", 121))
                steps = max(24, min(30, int(shot.get("steps", 26))))
                cfg = float(shot.get("cfg", 5.0))
                shift = float(shot.get("shift", 8.0))
                seed = int(shot["seed"]) if shot.get("seed") is not None else random.randint(1, 2**31 - 1)
                negative_prompt = shot.get("negative_prompt")

                kf_path = Path(
                    shot.get("keyframe_path") or (keyframes_in_dir / f"shot_{shot_idx:03d}.png")
                )
                if not kf_path.exists():
                    raise FileNotFoundError(f"Input keyframe not found for shot {shot_idx}: {kf_path}")

                with kf_path.open("rb") as f:
                    up_resp = await client.post(
                        f"{COMFY_URL}/upload/image",
                        files={"image": (kf_path.name, f, "image/png")},
                        data={"overwrite": "true"},
                    )
                    up_resp.raise_for_status()
                    uploaded_name = up_resp.json().get("name", kf_path.name)

                wf = _inject_workflow(
                    workflow=workflow_template,
                    prompt=prompt,
                    seed=seed,
                    frames=frames,
                    ref_image_name=uploaded_name,
                    steps=steps,
                    cfg=cfg,
                    shift=shift,
                    negative_prompt=negative_prompt,
                )

                client_id = str(uuid.uuid4())
                ws_uri = f"{COMFY_WS_URL}/ws?clientId={client_id}"
                async with websockets.connect(ws_uri, max_size=16 * 1024 * 1024) as ws:
                    p_resp = await client.post(
                        f"{COMFY_URL}/prompt",
                        json={"prompt": wf, "client_id": client_id},
                    )
                    p_resp.raise_for_status()
                    prompt_id = p_resp.json()["prompt_id"]

                    while True:
                        raw = await ws.recv()
                        if isinstance(raw, bytes):
                            continue
                        msg = json.loads(raw)
                        mtype = msg.get("type")
                        data = msg.get("data", {})
                        if mtype == "execution_error" and data.get("prompt_id") == prompt_id:
                            raise RuntimeError(f"ComfyUI execution error on shot {shot_idx}: {data}")
                        if mtype == "executing" and data.get("prompt_id") == prompt_id and data.get("node") is None:
                            break

                hist_resp = await client.get(f"{COMFY_URL}/history/{prompt_id}")
                hist_resp.raise_for_status()
                history = hist_resp.json().get(prompt_id, {})

                video_info: dict[str, Any] | None = None
                for _nid, node_out in history.get("outputs", {}).items():
                    for key in ("gifs", "videos", "images"):
                        for item in node_out.get(key) or []:
                            if str(item.get("filename", "")).lower().endswith((".mp4", ".webm", ".mov")):
                                video_info = item
                                break
                        if video_info:
                            break
                    if video_info:
                        break

                if not video_info:
                    raise RuntimeError(f"ComfyUI job {prompt_id} produced no video output.")

                dest_mp4 = clips_dir / f"shot_{shot_idx:03d}.mp4"
                view_resp = await client.get(
                    f"{COMFY_URL}/view",
                    params={
                        "filename": video_info["filename"],
                        "subfolder": video_info.get("subfolder", ""),
                        "type": video_info.get("type", "output"),
                    },
                )
                view_resp.raise_for_status()
                dest_mp4.write_bytes(view_resp.content)

                qc_frames = _extract_qc_keyframes(dest_mp4, qc_dir, shot_idx)
                results.append({
                    "shot_index": shot_idx,
                    "seed": seed,
                    "frames": frames,
                    "steps": steps,
                    "cfg": cfg,
                    "keyframe_in": str(kf_path),
                    "clip_path": str(dest_mp4),
                    "qc_keyframes": qc_frames,
                })
    finally:
        _kill_process_tree(proc.pid)
        try:
            log_file.close()
        except Exception:
            pass

    # Wait briefly for Windows WDDM/CUDA to release VRAM back below 500 MB
    deadline = time.monotonic() + 15.0
    vram_after = get_vram_used_mb()
    while time.monotonic() < deadline and vram_after >= VRAM_THRESHOLD_MB:
        time.sleep(0.5)
        vram_after = get_vram_used_mb()

    return {
        "episode_id": episode_id,
        "vram_before_mb": vram_before,
        "vram_after_mb": vram_after,
        "comfyui_log": str(log_path),
        "clips": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Subprocess-isolated Wan 2.2 I2V batch worker")
    parser.add_argument("--input-json", required=True, help="Path to I2V batch input JSON")
    parser.add_argument("--output-json", required=True, help="Path to write I2V batch output JSON")
    args = parser.parse_args()

    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    from pipeline.gpu_mutex import standalone_gpu

    with standalone_gpu():
        result = asyncio.run(_run_batch(payload))

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "ok",
        "clips": len(result["clips"]),
        "vram_after_mb": result["vram_after_mb"],
    }))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
