"""Single-card gate. The calibrated 7 GiB requirement is 7168 MiB."""

import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
import psutil
import pynvml

MIN_FREE = 7 * 1024


def free_mb():
    pynvml.nvmlInit()
    try:
        gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(gpu).free // (1024 * 1024)
    finally:
        pynvml.nvmlShutdown()


def engines(*, exclude_pid=None):
    for proc in psutil.process_iter(["name", "cmdline"]):
        if proc.pid == exclude_pid:
            continue
        if exclude_pid == os.getpid() and proc.pid == os.getppid():
            # Windows venv launchers wait for the real interpreter with the
            # same command line. They are not a second CUDA worker.
            args = proc.info["cmdline"] or []
            if args and Path(args[0]) == Path(sys.executable) and args[1:] == sys.orig_argv[1:]:
                continue
        name = (proc.info["name"] or "").casefold()
        if name in {
            "llama-server.exe", "resolve.exe", "comfyui.exe", "wan.exe",
            "blender.exe", "kdenlive.exe", "kdenlive_render.exe", "kdenlive-render.exe",
            "melt.exe", "melt-7.exe", "melt-qt6.exe",
        }:
            yield name
        if name.startswith("python"):
            args = proc.info["cmdline"] or []
            scripts = {Path(s).name.lower() for s in args if s.lower().endswith(".py")}
            if scripts & {
                "i2v_worker.py",
                "tts_worker.py",
                "qwen3_tts_runner.py",
                "wan.py",
                "generate.py",
            }:
                yield name
            elif "main.py" in scripts:
                try:
                    if "comfyui" in (" ".join(args) + proc.cwd()).casefold():
                        yield "ComfyUI"
                except psutil.NoSuchProcess:
                    continue


@contextmanager
def standalone_gpu():
    """Share the studio GPU lock when there is no episode Runtime."""
    from .runtime import win_job

    with win_job().gpu_lease():
        if list(engines(exclude_pid=os.getpid())) or free_mb() < MIN_FREE:
            raise RuntimeError(f"Engine still active or less than {MIN_FREE} MiB free")
        yield


class GpuMutex:
    def __init__(self, ctx):
        self.ctx = ctx
        self.lease = None

    def wait_free(self, timeout=90, *, min_free_mb=MIN_FREE):
        until = time.monotonic() + timeout
        while True:
            self.ctx.check()
            if not list(engines()) and free_mb() >= min_free_mb:
                return
            if time.monotonic() >= until:
                raise RuntimeError(f"Engine still active or less than {min_free_mb} MiB free")
            time.sleep(min(0.5, self.ctx.remaining()))

    def release_llm(self):
        if self.lease is None:
            from .runtime import win_job

            self.lease = win_job().gpu_lease()
        self.ctx.post("/api/models/unload", {})
        self.wait_free()

    def close(self):
        if self.lease:
            self.lease.close()
            self.lease = None
