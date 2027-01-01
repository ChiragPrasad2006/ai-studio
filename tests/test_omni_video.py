from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
import pytest

from pipeline.deadline import Cutoff
from pipeline.schemas import Episode, Scene
from pipeline.stages import stage_omni_video as omni
from pipeline.supervised_ui import SupervisedUI, UIError
from test_supervised_ui import screen


SELECTORS = {
    "window": "Gemini",
    "mode": "Deselect Videos",
    "new_scene": "New chat",
    "sidebar_expand": "Open sidebar",
    "tools_button": "Upload and tools",
    "create_video_item": "Create video",
    "deselect_images": "Deselect Images",
    "aspect_ratio_prefix": "Aspect ratio,",
    "aspect_ratio_portrait": "Portrait (9:16)",
    "format_prefix": "Format,",
    "format_video": "Video",
    "composer": "Enter a prompt for Gemini",
    "attachment": "Remove attachment",
    "generate": "Send message",
    "generating": "Stop response",
    "download": "Download video",
    "retryable": "having a hard time fulfilling your request",
}


@pytest.fixture
def episode(tmp_path, monkeypatch):
    ctx = Mock(root=tmp_path, folder=tmp_path / "episode-1")
    ctx.remaining.return_value = 1000
    (ctx.folder / "assets").mkdir(parents=True)
    config = ctx.root / "config/omni_ui.json"
    config.parent.mkdir()
    config.write_text(json.dumps(SELECTORS), encoding="utf-8")
    date = datetime.now(timezone.utc)
    ep = Episode(
        episode_id="episode-1",
        created_at_ist=date,
        deadline_ist=date,
        story_lane="original_format",
    )
    for idx in range(1, 4):
        keyframe = f"assets/keyframe_{idx:03d}.png"
        Image.new("RGB", (720, 900), color=(idx, 0, 0)).save(ctx.folder / keyframe)
        ep.scenes.append(
            Scene(
                idx=idx,
                phase="Story",
                bg_prompt="Square",
                image_prompt="Wide shot",
                motion_prompt=f"Scene {idx} motion",
                voice_line="Town narration",
                keyframe_path=keyframe,
                duration_sec=10,
            )
        )

    def wan_video(_ctx, pending):
        for scene in pending.scenes:
            scene.clip_path = f"clips/s{scene.idx:03}.mp4"

    monkeypatch.setattr(omni.wan, "video", Mock(side_effect=wan_video))
    monkeypatch.setattr(omni, "close_gemini", Mock(return_value=0))
    monkeypatch.setattr(
        omni,
        "sync_clip",
        lambda _ctx, raw, dest, _duration: dest.write_bytes(raw.read_bytes()),
    )
    return ctx, ep


def saved(ctx):
    return json.loads((ctx.folder / "omni_state.json").read_text(encoding="utf-8"))


def test_independent_scene_turns_and_hash_backed_resume(episode, monkeypatch):
    ctx, ep = episode
    calls = []

    def generate(_ctx, _selectors, task, output, before_submit):
        idx = len(calls) + 1
        assert task.keyframe.name == f"keyframe_{idx:03}.png"
        assert f"Scene {idx} motion" in task.motion_prompt
        assert all(
            f"Scene {other} motion" not in task.motion_prompt
            for other in range(1, 4)
            if other != idx
        )
        before_submit()
        assert saved(ctx)["scenes"][f"{idx:03}"]["submitted"] is True
        calls.append(task)
        output.write_bytes(task.motion_prompt.encode())

    monkeypatch.setattr(omni, "generate_scene", generate)
    omni.video(ctx, ep)
    omni.close_gemini.assert_called_once()
    state = saved(ctx)
    assert state["profile_id"] == "qwen35_9b_q8_86k"
    assert set(state["scenes"]) == {"001", "002", "003"}
    for scene in ep.scenes:
        assert state["scenes"][f"{scene.idx:03}"]["clip_sha256"] == omni.wan.digest(
            ctx.folder / scene.clip_path
        )
        scene.clip_path = ""
    omni.video(ctx, ep)
    assert len(calls) == 3
    assert all(scene.clip_path for scene in ep.scenes)
    omni.wan.video.assert_not_called()


@pytest.mark.parametrize(
    "error,reason", [(omni.OmniQuota, "quota"), (UIError, "failed")]
)
def test_fallback_preserves_completed_omni_scenes(episode, monkeypatch, error, reason):
    ctx, ep = episode

    def generate(_ctx, _selectors, task, output, before_submit):
        if task.keyframe.name == "keyframe_002.png":
            raise error("Retry permission cannot be inferred")
        before_submit()
        output.write_bytes(b"omni")

    driver = Mock(side_effect=generate)
    monkeypatch.setattr(omni, "generate_scene", driver)
    omni.video(ctx, ep, allow_wan_fallback=True)
    omni.close_gemini.assert_called_once()
    assert driver.call_count == 2
    assert saved(ctx)["fallback"] == reason
    assert saved(ctx)["scenes"]["002"]["attempts"] == 1
    assert [scene.idx for scene in omni.wan.video.call_args.args[1].scenes] == [2, 3]
    assert (ctx.folder / ep.scenes[0].clip_path).read_bytes() == b"omni"
    assert all(scene.clip_path for scene in ep.scenes)
    omni.video(ctx, ep, allow_wan_fallback=True)
    assert driver.call_count == 2


@pytest.mark.parametrize("submitted,max_calls", [(False, 2), (True, 1)])
def test_single_retry_only_before_submission(
    episode, monkeypatch, submitted, max_calls
):
    ctx, ep = episode

    def generate(_ctx, _selectors, _task, _output, before_submit):
        if submitted:
            before_submit()
        raise omni.OmniRetryable("Temporary provider error")

    driver = Mock(side_effect=generate)
    monkeypatch.setattr(omni, "generate_scene", driver)
    omni.video(ctx, ep, allow_wan_fallback=True)
    assert driver.call_count == max_calls
    assert saved(ctx)["scenes"]["001"]["attempts"] == max_calls
    assert saved(ctx)["fallback"] == "failed"
    omni.wan.video.assert_called_once()


@pytest.mark.parametrize("error", [Cutoff("Cutoff"), RuntimeError("Operator stop")])
def test_operator_stop_and_cutoff_propagate(episode, monkeypatch, error):
    ctx, ep = episode

    def generate(_ctx, _selectors, _task, _output, before_submit):
        before_submit()
        raise error

    driver = Mock(side_effect=generate)
    monkeypatch.setattr(omni, "generate_scene", driver)
    with pytest.raises(type(error), match=str(error)):
        omni.video(ctx, ep)
    omni.close_gemini.assert_called_once()
    omni.wan.video.assert_not_called()
    assert saved(ctx)["scenes"]["001"]["submitted"] is True
    omni.video(ctx, ep, allow_wan_fallback=True)
    assert driver.call_count == 1
    assert saved(ctx)["fallback"] == "interrupted"
    omni.wan.video.assert_called_once()


def test_missing_selector_enrollment_falls_back_without_ui(episode, monkeypatch):
    ctx, ep = episode
    (ctx.root / "config/omni_ui.json").unlink()
    driver = Mock()
    monkeypatch.setattr(omni, "generate_scene", driver)
    omni.video(ctx, ep, allow_wan_fallback=True)
    driver.assert_not_called()
    omni.close_gemini.assert_not_called()
    assert saved(ctx)["fallback"] == "unavailable"
    omni.wan.video.assert_called_once()


def test_omni_only_default_never_invokes_wan_on_quota(episode, monkeypatch):
    ctx, ep = episode

    def generate(_ctx, _selectors, task, output, before_submit):
        if task.keyframe.name == "keyframe_002.png":
            raise omni.OmniQuota("Daily limit reached")
        before_submit()
        output.write_bytes(b"omni")

    monkeypatch.setattr(omni, "generate_scene", Mock(side_effect=generate))
    with pytest.raises(UIError, match="quota"):
        omni.video(ctx, ep)
    omni.wan.video.assert_not_called()
    omni.close_gemini.assert_called_once()
    state = saved(ctx)
    assert state["fallback"] == "quota"
    assert state["scenes"]["001"]["clip_sha256"] is not None


@pytest.mark.parametrize(
    "initial,expected_error",
    [("Open file", UIError), ("Daily video limit reached", omni.OmniQuota)],
)
def test_blocked_or_quota_page_stops_before_any_input(
    tmp_path, monkeypatch, initial, expected_error
):
    (tmp_path / "Downloads").mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    ctx = Mock()
    ctx.remaining.return_value = 300
    call = Mock(
        side_effect=lambda name, **_: (
            {"state": "ai"}
            if name == "ControlStatus"
            else screen(initial, window="Gemini")
        )
    )

    @contextmanager
    def desktop(_ctx, window, stage):
        yield SupervisedUI(ctx, window, call, stage=stage)

    monkeypatch.setattr(omni, "launch_gemini", Mock())
    monkeypatch.setattr(omni, "desktop", desktop)
    selectors = omni.Selectors(**SELECTORS)
    task = omni.SceneTask(tmp_path / "keyframe_001.png", "Camera moves")
    dispatch = Mock()
    with pytest.raises(expected_error):
        omni.generate_scene(ctx, selectors, task, tmp_path / "raw.mp4", dispatch)
    assert all(c.args[0] in {"ControlStatus", "Snapshot"} for c in call.call_args_list)
    dispatch.assert_not_called()


def test_guarded_gemini_videos_format_lock_paste_submit_and_download(
    tmp_path, monkeypatch
):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    (downloads / "older.mp4").write_bytes(b"old")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    labels = omni.Selectors(**SELECTORS)
    task = omni.SceneTask(tmp_path / "keyframe_001.png", "Slow dolly shot in rain")
    ctx = Mock()
    ctx.remaining.return_value = 300
    phase = "initial"
    pasted = Mock()
    queued = Mock()
    actions = []

    def tree_for(p):
        rows = []
        if p == "initial":
            rows = [labels.new_scene, labels.deselect_images, (labels.composer, "")]
        elif p == "blank_chat":
            rows = [labels.new_scene, labels.tools_button, (labels.composer, "")]
        elif p == "tools_open":
            rows = [
                labels.new_scene,
                labels.tools_button,
                (labels.composer, ""),
                {"role": "menu item checkbox", "name": labels.create_video_item},
            ]
        elif p == "landscape_gif":
            rows = [
                labels.new_scene,
                labels.mode,
                "Format, GIF",
                "Aspect ratio, Landscape (16:9)",
                (labels.composer, "Describe your video"),
            ]
        elif p == "fmt_menu":
            rows = [
                labels.new_scene,
                labels.mode,
                "Format, GIF",
                "Aspect ratio, Landscape (16:9)",
                (labels.composer, "Describe your video"),
                {"role": "menu item radio button", "name": "Video"},
            ]
        elif p == "landscape_video":
            rows = [
                labels.new_scene,
                labels.mode,
                "Format, Video",
                "Aspect ratio, Landscape (16:9)",
                (labels.composer, "Describe your video"),
            ]
        elif p == "ar_menu":
            rows = [
                labels.new_scene,
                labels.mode,
                "Format, Video",
                "Aspect ratio, Landscape (16:9)",
                (labels.composer, "Describe your video"),
                {"role": "menu item radio button", "name": "Portrait (9:16)"},
            ]
        elif p == "portrait_ready":
            rows = [
                labels.new_scene,
                labels.mode,
                "Format, Video",
                "Aspect ratio, Portrait (9:16)",
                (labels.composer, "Describe your video"),
            ]
        elif p == "attached":
            rows = [
                labels.new_scene,
                labels.mode,
                "Format, Video",
                "Aspect ratio, Portrait (9:16)",
                labels.attachment,
                (labels.composer, "Describe your video"),
            ]
        elif p == "prompt":
            rows = [
                labels.new_scene,
                labels.mode,
                "Format, Video",
                "Aspect ratio, Portrait (9:16)",
                labels.attachment,
                (labels.composer, task.motion_prompt),
                labels.generate,
            ]
        elif p == "download":
            rows = [
                labels.new_scene,
                labels.mode,
                "Format, Video",
                "Aspect ratio, Portrait (9:16)",
                labels.download,
            ]
        lines = []
        idx = 1
        for item in rows:
            if isinstance(item, tuple):
                name, val = item
                lines.append(
                    f'│   ├── [#{idx}] (100,100) edit "{name}"  [action: fill]  [value:"{val}"]'
                )
            elif isinstance(item, dict):
                lines.append(
                    f'│   ├── [#{idx}] (100,100) {item["role"]} "{item["name"]}"  [action: click]'
                )
            else:
                lines.append(
                    f'│   ├── [#{idx}] (100,100) button "{item}"  [action: click]'
                )
            idx += 1
        head = (
            "Focused Window:\n"
            "Name    Depth  Status     Width  Height  Handle\n"
            "------  -----  ---------  -----  ------  ------\n"
            "Gemini      1  Maximized   1920    1080      43\n"
            "Opened Windows:\n"
        )
        return head + "\nUI Tree:\ndesktop\n├── window \"Gemini\"\n" + "\n".join(lines)

    def call(name, **args):
        nonlocal phase
        if name == "ControlStatus":
            return {"state": "ai"}
        if name == "Snapshot":
            return tree_for(phase)
        if name == "Click":
            actions.append((phase, args["label"]))
            if phase == "initial" and args["label"] == 1:
                phase = "initial"
                return "Single left clicked at (100,100)."
            transitions = {
                ("initial", 2): "blank_chat",
                ("blank_chat", 2): "tools_open",
                ("tools_open", 4): "landscape_gif",
                ("landscape_gif", 3): "fmt_menu",
                ("fmt_menu", 6): "landscape_video",
                ("landscape_video", 4): "ar_menu",
                ("ar_menu", 6): "portrait_ready",
                ("portrait_ready", 5): "portrait_ready",
                ("prompt", 7): "download",
                ("download", 5): "download",
            }
            key = (phase, args["label"])
            if key not in transitions:
                pytest.fail(f"Unexpected click at {key}")
            if key == ("prompt", 7):
                queued.assert_called_once()
            if key == ("download", 5):
                (downloads / "latest.mp4").write_bytes(b"\x00\x00\x00\x18ftypomni")
            phase = transitions[key]
            return "Single left clicked at (100,100)."
        if name == "Shortcut":
            assert args == {"shortcut": "ctrl+v"}
            assert phase == "portrait_ready"
            pasted.assert_called_once_with(43, task.keyframe)
            phase = "attached"
            return "Pressed shortcut"
        if name == "Type":
            assert phase == "attached" and args["text"] == task.motion_prompt
            phase = "prompt"
            return "Typed text"
        pytest.fail(f"Unexpected action {name} {args}")

    @contextmanager
    def desktop(_ctx, window, stage):
        yield SupervisedUI(ctx, window, call, stage=stage)

    monkeypatch.setattr(omni, "launch_gemini", Mock())
    monkeypatch.setattr(omni, "desktop", desktop)
    monkeypatch.setattr(omni, "offer_keyframe", pasted)
    target = tmp_path / "raw.mp4"
    omni.generate_scene(ctx, labels, task, target, queued)
    assert target.read_bytes().endswith(b"ftypomni")
