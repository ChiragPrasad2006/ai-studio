"""Phase 2 live GPU smoke test: ComfyUI (--lowvram) + Wan 2.2 TI2V-5B 49-frame 704x1280."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import httpx

import mcp_studio_server as srv


async def wait_for_comfyui(timeout_sec: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_sec
    async with httpx.AsyncClient(timeout=3.0) as client:
        while time.monotonic() < deadline:
            try:
                r = await client.get(f"{srv.COMFY_URL}/system_stats")
                if r.status_code == 200:
                    print("ComfyUI is UP:", r.json().get("system", {}))
                    return
            except Exception:
                pass
            await asyncio.sleep(1.5)
    raise TimeoutError("ComfyUI did not become reachable within timeout.")


async def main() -> None:
    await wait_for_comfyui()

    stop_flag = threading.Event()
    peak_vram = {"used_mb": 0.0}

    def poll_vram() -> None:
        while not stop_flag.is_set():
            try:
                stats = srv._get_vram_stats()
                if stats["used_mb"] > peak_vram["used_mb"]:
                    peak_vram["used_mb"] = stats["used_mb"]
            except Exception:
                pass
            time.sleep(0.5)

    t = threading.Thread(target=poll_vram, daemon=True)
    t.start()

    t0 = time.monotonic()
    try:
        res = await srv.generate_video_clip(
            episode_id="smoke_test",
            shot_index=0,
            prompt=(
                "cinematic vertical 9:16 shot of futuristic neon Bengaluru street in rain, "
                "cyberpunk auto-rickshaw gliding past glowing holographic signs, slow dolly-in, "
                "dramatic moody lighting"
            ),
            mode="t2v",
            seed=42,
            frames=49,
        )
    finally:
        stop_flag.set()
        t.join(timeout=2.0)

    elapsed = round(time.monotonic() - t0, 2)
    print(f"Render time (49 frames @ 704x1280): {elapsed}s")
    print(f"Peak VRAM during Wan 2.2: {peak_vram['used_mb']} MB")
    print("Clip & keyframes:", res)

    vram_after_free = await srv._free_comfyui_and_verify_vram(timeout_sec=20.0)
    print("VRAM after /free:", vram_after_free)
    for kf in res["keyframes"]:
        assert Path(kf).exists(), f"Missing keyframe: {kf}"
    print("PHASE 2 GPU SMOKE TEST PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
