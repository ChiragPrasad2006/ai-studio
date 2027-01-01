"""Bounded loopback requests and supervised process trees."""

from contextlib import contextmanager, suppress
from functools import cache
from pathlib import Path
from types import SimpleNamespace
import json
import os
import runpy
import tempfile
import threading
import time

import httpx
import psutil

from .gpu_mutex import GpuMutex, engines

BASE = "http://127.0.0.1:8000"


def require_headless():
    """Do not close the operator's browser or load the 35B model alongside it."""
    browsers = {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe",
                "vivaldi.exe", "opera.exe", "gemini.exe", "arc.exe"}
    for proc in psutil.process_iter(["name"]):
        if (proc.info["name"] or "").casefold() in browsers:
            raise RuntimeError("Close browsers and Gemini before headless research")


@cache
def win_job():
    path = (
        Path.home() / "Documents/GitHub/Automation-Agent/backend/execution/win_job.py"
    )
    return SimpleNamespace(**runpy.run_path(str(path)))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


SAFE_REASON_CODES = frozenset({
    "NO_CORROBORATED_STORIES",
    "PRIMARY_403_ONLY",
    "DURATION_OUT_OF_RANGE",
    "VIDEO_INPUT_INVALID",
    "VIDEO_DURATION_MISMATCH",
})


class StageError(RuntimeError):
    """Typed stage error carrying only a safe enum reason code."""

    def __init__(self, code, detail=""):
        if code not in SAFE_REASON_CODES:
            raise ValueError("Unsupported stage reason code")
        self.code = code
        self.detail = str(detail)[:300]
        self.stage = ""
        super().__init__(code)


class CommandFailed(RuntimeError):
    """Sanitized public exception with private, bounded diagnostics."""

    def __init__(self, executable, exit_code, stdout="", stderr=""):
        super().__init__(f"{Path(executable).name} exited {exit_code}")
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr


def _output_tail(path, limit=65536):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - limit))
        return stream.read().decode("utf-8", errors="replace")


class Runtime:
    def __init__(self, root, folder, deadline, dry=False):
        self.root, self.folder, self.deadline, self.dry = root, folder, deadline, dry
        self.gpu = GpuMutex(self)
        self.client = httpx.Client(base_url=BASE, trust_env=False)
        self.llm_requested = False

    def remaining(self):
        return self.deadline.remaining()

    def check(self):
        remaining = self.remaining()
        if not self.dry:
            wait_until = time.monotonic() + min(remaining, 15.0)
            while True:
                response = self.client.get(
                    "/api/studio/status", timeout=min(self.remaining(), 3)
                )
                health = response.raise_for_status().json()
                if health.get("stopped") is not False:
                    raise RuntimeError("Operator stop")
                if health.get("discord") is True:
                    break
                if time.monotonic() >= wait_until:
                    raise RuntimeError("Discord disconnected")
                time.sleep(min(1.0, self.remaining()))
            self.remaining()

    def post(self, path, data, timeout=320):
        self.check()
        if not path.startswith("/api/") or self.dry:
            raise RuntimeError("Unexpected live request")
        if path == "/api/models/switch":
            if data.get("profile_id") == "qwen35_35b_a3b_think_32k":
                require_headless()
            if any(name != "llama-server.exe" for name in engines()):
                raise RuntimeError("Media engine active during model switch")
            self.llm_requested = True
        result = self.client.post(
            path, json=data, timeout=min(timeout, self.remaining())
        )
        if path == "/api/models/switch" and result.is_error:
            self.llm_requested = False
        result.raise_for_status()
        self.remaining()
        if path == "/api/models/unload":
            self.llm_requested = False
        return result.json()

    def report(self, message):
        if not self.dry:
            try:
                self.client.post(
                    "/api/studio/report", json={"message": message[:800]}, timeout=3
                ).raise_for_status()
            except httpx.HTTPError:
                save(
                    self.folder / "undelivered_notice.json", {"message": message[:800]}
                )

    def close(self):
        if self.llm_requested:
            with suppress(httpx.HTTPError):
                self.client.post(
                    "/api/models/unload", json={}, timeout=5
                ).raise_for_status()
        self.gpu.close()
        self.client.close()

    @contextmanager
    def process(self, argv, *, cwd=None, env=None, stdout=None, stderr=None, stdin=None):
        self.check()
        api = win_job()
        base = {
            k: os.environ[k]
            for k in (
                "APPDATA",
                "LOCALAPPDATA",
                "PROGRAMDATA",
                "WINDIR",
                "NUMBER_OF_PROCESSORS",
                "OS",
                "PROCESSOR_ARCHITECTURE",
                "PUBLIC",
                "ProgramFiles",
                "ProgramFiles(x86)",
                "ProgramW6432",
                "CommonProgramFiles",
                "CommonProgramFiles(x86)",
                "CommonProgramW6432",
                "ALLUSERSPROFILE",
                "HOMEPATH",
                "HOMEDRIVE",
                "COMPUTERNAME",
                "USERDOMAIN",
                "SystemDrive",
                "SESSIONNAME",
            )
            if k in os.environ
        }
        base.update(env or {})
        base.pop("PYTHONPATH", None)
        with (
            api.WindowsJobObject() as job,
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
        ):
            proc = api.spawn_suspended(
                list(map(str, argv)),
                cwd=cwd or self.root,
                env=api.default_child_env(base),
                stdout_path=stdout or Path(tmp) / "out",
                stderr_path=stderr or Path(tmp) / "err",
                stdin_path=stdin,
            )
            try:
                try:
                    job.assign(proc.process_handle)
                except OSError:
                    api.terminate_process(proc)
                    raise
                api.resume(proc)
                proc.close_thread()
                timer = threading.Timer(self.remaining(), job.terminate)
                timer.daemon = True
                timer.start()
                try:
                    yield proc
                finally:
                    timer.cancel()
                    timer.join()
            finally:
                job.close()
                proc.wait(2000)
                proc.close_thread()
                proc.close_process()

    def run(self, argv, *, cwd=None, timeout=None, env=None, stdin=None):
        end = time.monotonic() + min(timeout or self.remaining(), self.remaining())
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out, err = Path(tmp) / "stdout", Path(tmp) / "stderr"
            with self.process(argv, cwd=cwd, env=env, stdout=out, stderr=err, stdin=stdin) as proc:
                while not proc.wait(
                    max(1, int(min(1, self.remaining(), end - time.monotonic()) * 1000))
                ):
                    self.check()
                    if time.monotonic() >= end:
                        raise TimeoutError("Worker timed out")
                self.check()
                if proc.exit_code() != 0:
                    raise CommandFailed(
                        argv[0], proc.exit_code(), _output_tail(out), _output_tail(err)
                    )
            return out.read_text(encoding="utf-8", errors="replace")
