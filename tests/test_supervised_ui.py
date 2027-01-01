from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from pipeline.publisher import PublisherAdapter
from pipeline.supervised_ui import SupervisedUI, UIError, WindowsMCP


def screen(*items, window="Gemini", handle=43):
    rows = ["desktop", f'└── window "{window}"']
    for index, item in enumerate(items):
        if isinstance(item, tuple):
            name, value = item
            rows.append(
                f'    ├── [#{index}] (100,150) edit "{name}"  [action: fill]  [value:"{value}"]'
            )
        else:
            rows.append(
                f'    ├── [#{index}] (100,150) button "{item}"  [action: click]'
            )
    return (
        f"Focused Window:\nName Depth Status Width Height Handle\n-----\n"
        f"{window} 0 Maximized 1920 1080 {handle}\n\nOpened Windows:\n"
        f"UI Tree:\n" + "\n".join(rows)
    )


def desktop_mock(*frames, window="Gemini"):
    ctx = Mock()
    queue = iter(frames)
    calls = []

    def call(name, **args):
        calls.append((name, args))
        if name == "ControlStatus":
            return {"state": "ai"}
        if name == "Snapshot":
            return next(queue)
        if name == "Type":
            return "Typed text"
        return "Single left clicked at (100,150)."

    return SupervisedUI(ctx, window, call), calls


def test_action_uses_fresh_label_and_verifies():
    ui, calls = desktop_mock(
        screen("Send message"), screen("Other", "Send message"), screen("Stop response")
    )
    ui.snapshot()
    ui.click("Send message", lambda view: "Stop response" in view.text)
    assert [name for name, _ in calls] == [
        "ControlStatus",
        "Snapshot",
        "ControlStatus",
        "Snapshot",
        "Click",
        "ControlStatus",
        "Snapshot",
    ]
    assert calls[4][1] == {"label": 1}
    assert ui.ctx.check.call_count >= len(calls)


@pytest.mark.parametrize(
    "frame",
    [
        screen("Send message", "CAPTCHA"),
        screen("Sign in"),
        screen("2FA"),
        screen("Send message", "Send message"),
        screen("Send message", window="Instagram"),
        screen("Send message") + '\n└── window "Unknown"',
        screen("Send message") + "\n\nTree truncated",
    ],
)
def test_unsafe_target_aborts_before_input(frame):
    ui, calls = desktop_mock(frame)
    with pytest.raises(UIError):
        ui.click("Send message", lambda view: True)
    assert [name for name, _ in calls] == ["ControlStatus", "Snapshot"]


def test_no_replay_on_changed_window():
    ui, calls = desktop_mock(screen("Send message"), screen("Stop response", handle=41))
    with pytest.raises(UIError):
        ui.click("Send message", lambda view: True)
    assert sum(name == "Click" for name, _ in calls) == 1


def test_kill_checked_between_snapshot_and_action():
    ui, calls = desktop_mock(screen("Send message"))
    ui.ctx.check.side_effect = [None, None, RuntimeError("kill")]
    with pytest.raises(RuntimeError, match="kill"):
        ui.click("Send message", lambda view: True)
    assert calls[-1][0] == "Snapshot"


def test_type_readback_required():
    ui, calls = desktop_mock(
        screen(("Enter a prompt for Gemini", "")),
        screen(("Enter a prompt for Gemini", "wrong")),
    )
    with pytest.raises(UIError):
        ui.type("Enter a prompt for Gemini", "prompt")
    assert calls[2] == (
        "Type",
        {"label": 0, "clear": True, "press_enter": False, "text": "prompt"},
    )


def test_type_accepts_clear_placeholder_warning_with_exact_readback():
    def call(name, **args):
        if name == "ControlStatus":
            return {"state": "ai"}
        if name == "Snapshot":
            return screen(("Enter a prompt for Gemini", "hello"))
        return (
            "Typed hello at (1104,535). Warning: EditControl 'Enter a prompt for Gemini' "
            "still held text after clearing (Home, Shift+End, Backspace, then UIA ValuePattern). "
            "Field reads back 'hello'."
        )

    ui = SupervisedUI(Mock(), "Gemini", call)
    ui.type("Enter a prompt for Gemini", "hello")


def test_mcp_discovery_and_no_retry_on_timeout():
    ctx = Mock()
    ctx.remaining.return_value = 200
    methods = []

    def handle(request):
        import json

        body = json.loads(request.content)
        methods.append(body["method"])
        if methods[-1] == "notifications/initialized":
            return httpx.Response(202)
        if methods[-1] == "initialize":
            result = {"protocolVersion": "2025-06-18"}
        elif methods[-1] == "tools/list":
            result = {
                "tools": [
                    {
                        "name": name,
                        "inputSchema": {
                            "type": "object",
                            "properties": {"label": {"type": "integer"}},
                        },
                    }
                    for name in (
                        "Click",
                        "Snapshot",
                        "Type",
                        "ControlStatus",
                        "Clipboard",
                        "Shortcut",
                        "Scroll",
                    )
                ]
            }
        else:
            raise httpx.ReadTimeout("unverified click")
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": body["id"], "result": result}
        )

    with httpx.Client(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)
    ) as client:
        mcp = WindowsMCP(ctx, client)
        mcp.start()
        with pytest.raises(UIError):
            mcp.call("Click", label="wrong")
        with pytest.raises(UIError):
            mcp.call("Click", label=1)
        assert methods.count("tools/call") == 1


def test_publisher_rejects_changed_media(tmp_path):
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"other")
    adapter = PublisherAdapter(Mock(), expected_sha256=sha256(b"approved").hexdigest())
    with pytest.raises(UIError, match="digest"):
        adapter.publish("youtube", video, SimpleNamespace())


def test_taskbar_buttons_unreachable():
    frame = screen("Other").replace("└── window", "├── window")
    frame += '\n└── window "Taskbar"\n    └── [#9] (12,120) button "Send message"  [action: click]'
    ui, calls = desktop_mock(frame)
    with pytest.raises(UIError):
        ui.click("Send message", lambda view: True)
    assert calls[-1][0] == "Snapshot"


def test_download_guard_rejects_ambiguous_or_old_response():
    from pipeline.stages.stage_gemini_assets import image_ready, DOWNLOAD
    from pipeline.supervised_ui import Snapshot

    old = screen(DOWNLOAD) + '\n    └── text "marker"'
    assert not image_ready(Snapshot(old, "Gemini"), "marker")
    with pytest.raises(UIError):
        image_ready(Snapshot(screen(DOWNLOAD, DOWNLOAD), "Gemini"), "marker")
    response = screen(DOWNLOAD).replace(
        "    ├── [#0]",
        '    └── group "Response"\n        ├── text "marker"\n        └── [#0]',
    )
    assert image_ready(Snapshot(response, "Gemini"), "marker")


def test_gemini_selector_abort(monkeypatch):
    from pipeline.stages.stage_gemini_script import GeminiUIAdapter, NEON

    ui, calls = desktop_mock(
        screen("Open mode picker, currently Auto"),
        screen("Open mode picker, currently Auto"),
        screen("Other model"),
    )
    diagnostic = Mock()
    monkeypatch.setattr(ui, "diagnostic", diagnostic)
    with pytest.raises(UIError):
        GeminiUIAdapter(ui).select(NEON)
    diagnostic.assert_called_once()
    assert sum(name == "Click" for name, _ in calls) == 1


def test_live_gemini_siblings_and_error_screenshot(tmp_path):
    from pipeline.supervised_ui import Snapshot

    frame = (
        screen("Enter a prompt for Gemini")
        + '\n├── window ""\n├── window "Windows Input Experience"\n└── window "Taskbar"'
    )
    assert Snapshot(frame, "Gemini").find("Enter a prompt for Gemini").label == 0

    ctx = Mock(folder=tmp_path)
    def call(name, **args):
        if name == "Snapshot":
            from pathlib import Path

            Path(args["save_path"]).write_bytes(b"\x89PNG\r\n\x1a\n")
            return "saved"
        return {"state": "ai"}

    ui = SupervisedUI(ctx, "Gemini", call, stage="script")
    path = ui.save_error_screenshot()
    assert path is not None and path.name.startswith("ui_error_script_") and path.is_file()
    ctx.report.assert_called_once()


def test_gemini_script_and_assets(tmp_path, monkeypatch):
    import json
    from PIL import Image
    from pipeline.schemas import Topic
    from pipeline.stages import (
        stage_gemini_assets as assets,
        stage_gemini_script as script,
    )

    ep = SimpleNamespace(
        topics_verified=[
            Topic(
                title="Story",
                summary="Summary",
                primary_sources=["https://example.org"],
            )
        ]
    )
    ctx = Mock(folder=tmp_path)
    ctx.remaining.return_value = 120
    ctx.post.return_value = {
        "profile_id": script.PROFILE,
        "llama_status": {"running": True, "base_url": "http://localhost:8081"},
    }
    data = {
        "selected_topic": "Story",
        "characters": ["Cast"],
        "scenes": [
            {
                "idx": i,
                "phase": "Arrival",
                "bg_prompt": "Room",
                "image_prompt": "Pose",
                "motion_prompt": "Pan",
                "voice_line": "[gasp] Hello",
            }
            for i in (1, 2)
        ],
        "publish_metadata": {"title": "Title", "hashtags": ["#story"]},
    }
    gemini = Mock()
    gemini.script.side_effect = lambda prompt: (
        prompt.split()[4] + "\n" + json.dumps(data)
    )
    monkeypatch.setattr(script.GeminiUIAdapter, "open", lambda _, **kw: nullcontext(gemini))
    script.run(ctx, ep)
    assert ep.selected_topic == "Story"
    gemini.ui.snapshot.return_value.text = {ep.gemini_marker}
    generated = []

    def generate(adapter, target, prompt):
        generated.append(target.name)
        Image.new("RGB", (720, 1280)).save(target)

    monkeypatch.setattr(assets, "generate", generate)
    assets.run(ctx, ep)
    assert generated == [
        "characters.png",
        "bg_001.png",
        "keyframe_001.png",
        "keyframe_002.png",
    ]
    assert ep.scenes[0].bg_path == ep.scenes[1].bg_path
    assert assets.image_valid(tmp_path / ep.character_sheet)
    (tmp_path / ep.character_sheet).write_bytes(b"invalid")
    assert not assets.image_valid(tmp_path / ep.character_sheet)


def test_qwen_repair_is_local_and_schema_checked(monkeypatch):
    from pipeline.stages import stage_gemini_script as script

    ctx = Mock()
    ctx.remaining.return_value = 20
    client = Mock()
    client.__enter__ = Mock(return_value=client)
    client.__exit__ = Mock(return_value=None)
    monkeypatch.setattr(script.httpx, "Client", lambda **kw: client)
    with pytest.raises(UIError):
        script.parse_script(ctx, "malformed", "https://example.org:8081")
    client.post.assert_not_called()
    client.post.return_value.json.return_value = {
        "choices": [{"message": {"content": "{}"}}]
    }
    with pytest.raises(UIError):
        script.parse_script(ctx, "malformed", "http://127.0.0.1:8081")
    body = client.post.call_args.kwargs["json"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"]["schema"] == script.Script.model_json_schema()


@pytest.mark.parametrize("platform", ["youtube", "instagram"])
def test_publisher_supervised_forms(tmp_path, monkeypatch, platform):
    from pipeline import publisher

    video = tmp_path / "episode.mp4"
    video.write_bytes(b"approved")
    metadata = SimpleNamespace(title="Title", description="Text", hashtags=["#short"])
    window = "YouTube Studio" if platform == "youtube" else "Instagram"
    if platform == "youtube":
        fields = [("Title", "Title"), ("Description", "Text #short")]
        button, confirmation = "Publish", "Video published"
    else:
        fields = [("Write a caption", "Title Text #short")]
        button, confirmation = "Share", "Your reel has been shared"

    def form(n):
        values = [
            (name, value if i < n else "") for i, (name, value) in enumerate(fields)
        ]
        return screen(video.name, *values, "Public", button, window=window).replace(
            '"Public"  [action: click]', '"Public"  [action: click]  [selected]'
        )

    frames = [form(0)] * (2 if platform == "youtube" else 1)
    for index in range(len(fields)):
        frames += [form(index), form(index + 1)]
    frames += [form(len(fields)), screen(confirmation, window=window)]
    ui, calls = desktop_mock(*frames, window=window)
    monkeypatch.setattr(publisher, "desktop", lambda *args: nullcontext(ui))
    adapter = PublisherAdapter(ui.ctx, expected_sha256=sha256(b"approved").hexdigest())
    adapter.publish(platform, video, metadata)
    assert sum(name == "Click" for name, _ in calls) == 1


def test_mcp_091_desktop_indentation():
    from pipeline.supervised_ui import Snapshot

    tree = (
        screen("Send message")
        .replace("desktop\n", "desktop\n    ")
        .replace("\n    ├── [", "\n        ├── [")
    )
    assert Snapshot(tree, "Gemini").find("Send message").label == 0
    with pytest.raises(UIError):
        Snapshot(tree + '\n        └── window "Other"', "Gemini")


def test_gemini_transient_error_retries_once_then_fails(tmp_path, monkeypatch):
    from pipeline.stages import stage_gemini_assets as assets
    from pipeline.supervised_ui import Snapshot

    clean = Snapshot(screen("Copy"), "Gemini")
    err_view = Snapshot(
        screen("Copy")
        + '\n    └── text "I\'m having a hard time fulfilling your request"',
        "Gemini",
    )
    ready_view = Snapshot(screen("Copy"), "Gemini")

    gemini = Mock()
    gemini.ui.snapshot.return_value = clean
    gemini.ui.wait.side_effect = [err_view, ready_view]
    monkeypatch.setattr(assets, "image_ready", lambda view, marker: view is ready_view)
    downloaded = []
    monkeypatch.setattr(
        assets, "download", lambda ui, target, marker: downloaded.append(target.name)
    )
    target = tmp_path / "keyframe_002.png"
    assets.generate(gemini, target, "Scene 2")
    assert gemini.submit.call_count == 2
    assert downloaded == ["keyframe_002.png"]

    # Two consecutive transient errors must still raise UIError (max 1 retry).
    gemini.submit.reset_mock()
    gemini.ui.wait.side_effect = [err_view, err_view]
    with pytest.raises(UIError, match="transient generation error"):
        assets.generate(gemini, target, "Scene 2")
    assert gemini.submit.call_count == 2


def test_gemini_launch_and_close_tray_cleanup(tmp_path, monkeypatch):
    from pipeline.stages import stage_gemini_script as script

    gemini_dir = tmp_path / "Google/Gemini"
    gemini_dir.mkdir(parents=True)
    exe = gemini_dir / "Gemini.exe"
    exe.write_bytes(b"stub")
    other_exe = tmp_path / "Other/chrome.exe"
    other_exe.parent.mkdir(parents=True)
    other_exe.write_bytes(b"other")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    user32 = Mock()
    monkeypatch.setattr(script.ctypes, "windll", SimpleNamespace(user32=user32))
    monkeypatch.setattr(script.time, "sleep", lambda _: None)

    ctx = Mock()
    ctx.remaining.return_value = 30
    popen = Mock()
    monkeypatch.setattr(script.subprocess, "Popen", popen)
    hwnd_seq = iter([[], [101], [202]])
    monkeypatch.setattr(script, "_gemini_hwnds", lambda *a, **kw: next(hwnd_seq))

    assert script.launch_gemini(ctx) == 101
    popen.assert_called_once()
    assert popen.call_args.args[0] == [str(exe)]
    user32.ShowWindow.assert_called_with(101, 3)
    user32.SetForegroundWindow.assert_called_with(101)

    # Already visible window skips launching again.
    assert script.launch_gemini(ctx) == 202
    assert popen.call_count == 1

    # close_gemini targets only processes under Google/Gemini (including tray helpers)
    # and never touches unrelated executables.
    main_proc = Mock(pid=10, info={"pid": 10, "exe": str(exe)})
    tray_proc = Mock(pid=11, info={"pid": 11, "exe": str(gemini_dir / "app-1/GeminiAppLauncher.exe")})
    other_proc = Mock(pid=99, info={"pid": 99, "exe": str(other_exe)})
    monkeypatch.setattr(script.psutil, "process_iter", lambda attrs: [main_proc, tray_proc, other_proc])
    monkeypatch.setattr(script, "_gemini_hwnds", lambda *a, **kw: [101])
    monkeypatch.setattr(script.psutil, "wait_procs", lambda procs, timeout: ([], procs))
    assert script.close_gemini(timeout=0.1) == 2
    user32.PostMessageW.assert_called_once_with(101, 0x0010, 0, 0)
    main_proc.terminate.assert_called_once()
    tray_proc.terminate.assert_called_once()
    main_proc.kill.assert_called_once()
    tray_proc.kill.assert_called_once()
    other_proc.terminate.assert_not_called()
    other_proc.kill.assert_not_called()


def test_gemini_script_retries_once_on_transient_response(tmp_path, monkeypatch):
    import json
    from pipeline.schemas import Topic
    from pipeline.stages import stage_gemini_script as script

    ep = SimpleNamespace(
        topics_verified=[
            Topic(title="Story", summary="Summary", primary_sources=["https://example.org"])
        ]
    )
    ctx = Mock(folder=tmp_path, root=tmp_path)
    ctx.remaining.return_value = 120
    ctx.post.return_value = {
        "profile_id": script.PROFILE,
        "llama_status": {"running": True, "base_url": "http://127.0.0.1:8081"},
    }
    valid_payload = json.dumps(
        {
            "selected_topic": "Story",
            "characters": ["Alder Wick"],
            "scenes": [
                {
                    "idx": 1,
                    "phase": "Opening",
                    "bg_prompt": "Ship deck",
                    "image_prompt": "Lantern",
                    "motion_prompt": "Pan",
                    "voice_line": "[pause] Mystery.",
                }
            ],
            "publish_metadata": {"title": "Title", "hashtags": ["#story"]},
        }
    )
    closed = []
    monkeypatch.setattr(script, "close_gemini", lambda: closed.append(True))
    gemini = Mock()
    calls = []

    def fake_script(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
        marker = prompt.split("literal marker ")[1].split()[0]
        return f"{marker}\n{valid_payload}"

    gemini.script.side_effect = fake_script
    monkeypatch.setattr(script.GeminiUIAdapter, "open", lambda _, **kw: nullcontext(gemini))
    script.run(ctx, ep)
    assert len(calls) == 2 and closed == [True]
    assert ep.selected_topic == "Story"
