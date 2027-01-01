"""Restricted windows-mcp 0.9.1 client. Never log desktop or clipboard contents."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
import re
import secrets
import shutil
import socket
import time
from uuid import uuid4

import httpx
import jsonschema


class UIError(RuntimeError):
    pass


TOOLS = {"Snapshot", "Click", "Type", "Clipboard", "Shortcut", "Scroll", "ControlStatus"}


class WindowsMCP:
    def __init__(self, ctx, client):
        self.ctx = ctx
        self.client = client
        self.seq = 0

    def rpc(self, method, params, *, cleanup=False):
        if not cleanup:
            self.ctx.check()
        self.seq += 1
        request = {"jsonrpc": "2.0", "method": method, "params": params}
        if method != "notifications/initialized":
            request["id"] = self.seq
        try:
            timeout = 2 if cleanup else min(30, self.ctx.remaining())
            response = self.client.post("/mcp", json=request, timeout=timeout)
            response.raise_for_status()
            if method == "notifications/initialized":
                return
            if len(response.content) > 1_000_000:
                raise UIError("Oversized desktop response")
            data = response.json()
            if data["id"] != self.seq or data.get("error"):
                raise UIError("MCP request rejected")
            return data["result"]
        except httpx.ConnectError:
            if method == "initialize":
                raise
            raise UIError("Windows MCP disconnected") from None
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            raise UIError("Windows MCP response unavailable") from None

    def start(self):
        until = time.monotonic() + 60
        while True:
            try:
                result = self.rpc(
                    "initialize",
                    {
                        "clientInfo": {"name": "ai-studio", "version": "1"},
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                    },
                )
                break
            except httpx.ConnectError:
                if self.process.wait(0):
                    raise UIError("Windows MCP exited before initialization") from None
                if time.monotonic() >= until:
                    raise UIError("Windows MCP startup timed out") from None
                time.sleep(0.25)
        self.client.headers["MCP-Protocol-Version"] = result["protocolVersion"]
        self.rpc("notifications/initialized", {})
        tools = self.rpc("tools/list", {})
        self.schemas = {tool["name"]: tool["inputSchema"] for tool in tools["tools"]}
        if self.schemas.keys() != TOOLS or tools.get("nextCursor"):
            raise UIError("Unexpected Windows MCP capabilities")

    def call(self, name, **args):
        if name not in TOOLS:
            raise UIError("Disallowed desktop tool")
        try:
            jsonschema.validate(args, self.schemas[name])
        except jsonschema.ValidationError:
            raise UIError("Invalid desktop tool arguments") from None
        result = self.rpc(
            "tools/call",
            {"name": name, "arguments": args},
            cleanup=name == "ControlStatus" and args.get("release") is True,
        )
        if result.get("isError"):
            raise UIError(f"Windows MCP {name} failed")
        if name == "ControlStatus":
            return result["structuredContent"]
        blocks = result["content"]
        if name == "Snapshot" and args.get("save_path") and blocks and blocks[0]["type"] == "text":
            return blocks[0]["text"]
        if len(blocks) != 1 or blocks[0]["type"] != "text":
            raise UIError("Unexpected Windows MCP result")
        return blocks[0]["text"]


@contextmanager
def connection(ctx):
    ctx.check()
    uvx = shutil.which("uvx")
    if not uvx:
        raise UIError("Install uvx and cache windows-mcp==0.9.1")
    with socket.socket() as local:
        local.bind(("127.0.0.1", 0))
        port = local.getsockname()[1]
    key = secrets.token_urlsafe(32)
    env = {
        k: os.environ[k]
        for k in (
            "SYSTEMROOT",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
            "TEMP",
            "TMP",
            "PATH",
            "COMSPEC",
        )
        if k in os.environ
    }
    env.update(
        WINDOWS_MCP_AUTH_KEY=key,
        FASTMCP_JSON_RESPONSE="true",
        ANONYMIZED_TELEMETRY="false",
        WINDOWS_MCP_WATCHDOG="false",
        WINDOWS_MCP_MAX_TREE_ELEMENTS="4000",
    )
    args = [
        uvx,
        "--offline",
        "windows-mcp==0.9.1",
        "serve",
        "--transport",
        "streamable-http",
        "--stateless-http",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tools",
        ",".join(sorted(TOOLS)),
        "--control",
        "--control-policy",
        "balanced",
        "--language",
        "en",
    ]
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json, text/event-stream",
    }
    with (
        ctx.process(args, env=env) as process,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}", trust_env=False, headers=headers
        ) as client,
    ):
        mcp = WindowsMCP(ctx, client)
        mcp.process = process
        mcp.start()
        yield mcp


@contextmanager
def desktop(ctx, window, stage="ui"):
    with connection(ctx) as mcp:
        ui = SupervisedUI(ctx, window, mcp.call, stage=stage)
        try:
            yield ui
        except UIError:
            ui.save_error_screenshot()
            try:
                mcp.call("ControlStatus", release=True)
            except UIError:
                pass
            raise
        except BaseException:
            # Preserve kill/deadline and uncertain-dispatch errors on shutdown.
            try:
                mcp.call("ControlStatus", release=True)
            except UIError:
                pass
            raise
        else:
            mcp.call("ControlStatus", release=True)


WINDOWS = {"Gemini", "Omni", "YouTube Studio", "Instagram"}
BLOCKED = re.compile(
    r"captcha|verify (?:your identity|you(?:'re| are) human)|two[- ](?:factor|step)|"
    r"\b2fa\b|verification code|password|sign in|log in|login|security check|"
    r"permission required|consent|cookie preferences|accept cookies|"
    r"authentication required|verify your account|security code|confirm your identity|"
    r"allow access|grant access|enable notifications|open file|save as|"
    r"\b(?:dialog|popup|alert|alertdialog|modal)\b|unexpected error|try again",
    re.I,
)
CONTROL = re.compile(
    r'^[ │├└─]+\[#(\d+)\] \(-?\d+,-?\d+\) ([a-z ]+) "(.*?)"  '
    r"\[action: (click|fill|select|toggle)\](.*)$"
)


@dataclass(frozen=True)
class Control:
    label: int
    role: str
    name: str
    action: str
    details: str


class Snapshot:
    def __init__(self, text, window):
        if isinstance(text, str) and text.startswith('["'):
            import json

            try:
                parsed = json.loads(text)
                if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], str):
                    text = parsed[0]
            except ValueError:
                pass
        head, sep, tree = text.partition("UI Tree:\n")
        focused, _, opened = head.partition("Focused Window:\n")[2].partition(
            "Opened Windows:"
        )
        rows = focused.strip().splitlines()
        if (
            not sep
            or len(rows) != 3
            or not re.fullmatch(
                rf"{re.escape(window)}\s+\d+\s+(?:Maximized|Normal)\s+\d+\s+\d+\s+\d+",
                rows[-1],
            )
        ):
            raise UIError("Unexpected focused window")
        if BLOCKED.search(opened):
            raise UIError("Unexpected desktop prompt")
        self.handle = int(rows[-1].split()[-1])
        if "\n\n" in tree.strip():
            raise UIError("Desktop prompt, incomplete capture or login wall")
        # windows-mcp includes Progman and the taskbars even on a dedicated desktop.
        # 0.9.1 indents every child of the synthetic desktop by four spaces.
        # Normalize that one level only. Nested windows must still fail closed.
        if tree.startswith(("desktop\n    ├── window ", "desktop\n    └── window ")):
            header, *children = tree.splitlines()
            if not all(row.startswith("    ") for row in children):
                raise UIError("Inconsistent desktop indentation")
            tree = "\n".join([header, *(row[4:] for row in children)])
        roots = list(re.finditer(r'^[├└]── window "(.*)"$', tree, re.M))
        if (
            not tree.startswith("desktop\n")
            or not roots
            or roots[0][1] != window
            or any(
                root[1]
                not in {
                    "",
                    "Desktop",
                    "Taskbar",
                    "Windows Input Experience",
                    "windows-mcp-flash",
                    "Internal Console Management Window",
                }
                for root in roots[1:]
            )
        ):
            raise UIError("Unexpected window or popup")
        if len(roots) > 1:
            tree = tree[: roots[1].start()]
        if BLOCKED.search(tree) or re.search(
            r'^[ │├└─]+window "', tree[roots[0].end() :], re.M
        ):
            raise UIError("Desktop prompt or login wall")
        self.controls = []
        self.text = set()
        self.lines = tree.splitlines()
        for line in self.lines:
            match = CONTROL.fullmatch(line)
            if match:
                number, role, name, action, details = match.groups()
                if '"  [action:' in name or '"  [action:' in details:
                    raise UIError("Ambiguous desktop control")
                self.controls.append(Control(int(number), role, name, action, details))
                self.text.add(name)
            else:
                static = re.fullmatch(
                    r'[ │├└─]+(?:text|static text|heading) "(.*)"', line
                )
                if static:
                    self.text.add(static.group(1))
        if not self.controls or len({c.label for c in self.controls}) != len(
            self.controls
        ):
            raise UIError("Missing or ambiguous desktop controls")

    def find(self, name, action="click"):
        choices = [c for c in self.controls if c.name == name and c.action == action]
        if len(choices) != 1:
            raise UIError("Expected exactly one matching desktop control")
        return choices[0]

    def find_prefix(self, prefix, action="click"):
        choices = [
            c
            for c in self.controls
            if c.name.startswith(prefix) and c.action == action
        ]
        if len(choices) != 1:
            raise UIError("Expected exactly one matching desktop control")
        return choices[0]

    def find_role(self, role, action="scroll"):
        choices = [c for c in self.controls if c.role == role and c.action == action]
        if len(choices) != 1:
            raise UIError("Expected exactly one matching desktop control")
        return choices[0]


class SupervisedUI:
    def __init__(self, ctx, window, call, stage="ui"):
        if window not in WINDOWS:
            raise UIError("Window outside allowlist")
        self.ctx = ctx
        self.window = window
        self.call = call
        self.stage = re.sub(r"[^A-Za-z0-9_-]", "_", str(stage or "ui"))[:32] or "ui"
        self.handle = None
        self.owned = False
        self._saved_error_png = False

    def snapshot(self):
        self.ctx.check()
        status = self.call("ControlStatus")
        if status.get("state") not in ({"ai"} if self.owned else {"ready", "ai"}):
            raise UIError("User takeover or desktop control unavailable")
        self.ctx.check()
        view = Snapshot(
            self.call("Snapshot", use_vision=False, use_dom=False), self.window
        )
        if self.handle is not None and view.handle != self.handle:
            raise UIError("Window handle changed")
        self.handle = view.handle
        return view

    def _act(self, name, **params):
        self.ctx.check()
        if name == "Shortcut" and params.get("shortcut") not in {
            "ctrl+a",
            "backspace",
            "ctrl+v",
        }:
            raise UIError("Disallowed desktop shortcut")
        answer = self.call(name, **params)
        self.owned = True
        after = self.snapshot()
        if name == "Click" and not re.fullmatch(
            r"Single left clicked at \(-?\d+,-?\d+\)\.", answer
        ):
            raise UIError("Unconfirmed desktop click")
        if name == "Type" and (
            not answer.startswith("Typed ")
            or (
                "Warning:" in answer
                and f"Field reads back '{params.get('text', '')}'." not in answer
            )
        ):
            raise UIError("Unconfirmed desktop typing")
        if name == "Shortcut" and not answer.startswith("Pressed "):
            raise UIError("Unconfirmed desktop shortcut")
        if name == "Scroll" and not answer.startswith("Scrolled "):
            raise UIError("Unconfirmed desktop scroll")
        return after

    def scroll(self, direction="down", wheel_times=20):
        if direction not in {"up", "down"}:
            raise UIError("Disallowed scroll direction")
        before = self.snapshot()
        docs = [c for c in before.controls if c.role == "document" and c.action == "scroll"]
        if len(docs) == 1:
            return self._act(
                "Scroll",
                label=docs[0].label,
                direction=direction,
                wheel_times=int(wheel_times),
            )
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        user32 = ctypes.windll.user32
        if self.handle is None or not user32.GetWindowRect(self.handle, ctypes.byref(rect)):
            raise UIError("Cannot locate Gemini scroll area")
        cx = int(rect.left + (rect.right - rect.left) * 0.65)
        cy = int(rect.top + (rect.bottom - rect.top) * 0.5)
        return self._act(
            "Scroll",
            loc=[cx, cy],
            direction=direction,
            wheel_times=int(wheel_times),
        )

    def scroll_down(self, wheel_times=20):
        return self.scroll("down", wheel_times=wheel_times)

    def click(self, name, verify, *, require=None):
        before = self.snapshot()
        if require and not require(before):
            raise UIError("Desktop precondition failed")
        item = before.find(name)
        if item.role not in {
            "button",
            "link",
            "menu item",
            "menuitem",
            "menu item radio button",
            "menu item checkbox",
            "list item",
            "listitem",
            "tab item",
        }:
            raise UIError("Unexpected desktop control type")
        after = self._act("Click", label=item.label)
        if not verify(after):
            raise UIError("Desktop click outcome unverified")
        return after

    def type(self, name, text, *, require=None):
        if not text or len(text) > 32000 or any(ord(ch) < 32 for ch in text):
            raise UIError("Invalid desktop input")
        before = self.snapshot()
        if require and not require(before):
            raise UIError("Desktop precondition failed")
        field = before.find(name, "fill")
        if field.role != "edit":
            raise UIError("Expected editable text control")
        if len(text) > 120:
            self._act("Click", label=field.label)
            self._act("Shortcut", shortcut="ctrl+a")
            self._act("Shortcut", shortcut="backspace")
            self.call("Clipboard", mode="set", text=text)
            after = self._act("Shortcut", shortcut="ctrl+v")
        else:
            after = self._act(
                "Type", label=field.label, text=text, clear=True, press_enter=False
            )
        if f'[value:"{text}"]' not in after.find(name, "fill").details:
            raise UIError("Desktop field read-back mismatch")

    def wait(self, predicate, timeout=300):
        end = time.monotonic() + timeout
        while True:
            view = self.snapshot()
            if predicate(view):
                return view
            if time.monotonic() >= end:
                raise UIError("Desktop state timed out")
            time.sleep(min(1, self.ctx.remaining()))

    def save_error_screenshot(self, stage=None):
        """Save a timestamped debug PNG inside the episode folder without masking UIError."""
        if self._saved_error_png:
            return None
        from pathlib import Path

        folder = getattr(self.ctx, "folder", None)
        if not isinstance(folder, Path):
            return None
        label = re.sub(r"[^A-Za-z0-9_-]", "_", str(stage or self.stage))[:32] or "ui"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = folder / f"ui_error_{label}_{stamp}.png"
        if path.exists():
            path = folder / f"ui_error_{label}_{stamp}_{uuid4().hex[:6]}.png"
        args = {
            "use_annotation": False,
            "use_ui_tree": False,
            "save_path": str(path),
        }
        try:
            import ctypes
            from ctypes import wintypes

            rect = wintypes.RECT()
            user32 = ctypes.windll.user32
            if (
                self.handle is not None
                and user32.GetForegroundWindow() == self.handle
                and user32.GetWindowRect(self.handle, ctypes.byref(rect))
            ):
                args["region"] = [rect.left, rect.top, rect.right, rect.bottom]
            self._saved_error_png = True
            folder.mkdir(parents=True, exist_ok=True)
            self.call("Snapshot", **args)
            if path.is_file():
                self.ctx.report(
                    f"UI error ({label}). Local screenshot {path.name}"
                )
            return path
        except Exception:
            return None

    def diagnostic(self):
        return self.save_error_screenshot()
