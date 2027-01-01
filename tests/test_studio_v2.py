import json
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest

from pipeline import runner, series
from pipeline.schemas import Episode
from pipeline.stages import stage_research as research
from scripts.episode_gate import gate


def fixture(tmp_path, key="ep2", **fields):
    folder = tmp_path / "episodes" / key
    folder.mkdir(parents=True)
    ctx = Mock(folder=folder, dry=False, root=tmp_path, deadline=runner.ManualLimit())
    ep = Episode(episode_id=key, created_at_ist=runner.now(), deadline_ist=ctx.deadline.target, **fields)
    for stage in runner.ORDER[:2]:
        runner.dry_run.produce(ctx, ep, stage)
        ep.checkpoints[stage] = runner.fingerprint(ctx, ep, stage, write=True)
    return ctx, ep


def pause(tmp_path, monkeypatch):
    ctx, ep = fixture(tmp_path)
    close = Mock()
    monkeypatch.setattr(runner.stage_gemini_script, "close_gemini", close)
    monkeypatch.setattr(runner.stage_gemini_assets, "run",
                        lambda ctx, ep: runner.dry_run.produce(ctx, ep, "ASSETS_DONE"))
    runner.drive(ctx, ep)
    close.assert_called_once()
    assert ep.stage == "AWAIT_ASSET_CLEANUP"
    assert gate(tmp_path) == "NO_ISSUES"
    return ctx, ep


def test_pause_and_reseal(tmp_path, monkeypatch, capsys):
    ctx, ep = pause(tmp_path, monkeypatch)
    endpoint, payload = ctx.post.call_args.args
    assert endpoint == "/api/studio/asset-cleanup"
    assert payload["folder"] == str(ctx.folder / "assets") + "\\"
    assert payload["filenames"] == ["characters.png", "bg_001.png", "keyframe_001.png"]
    assert payload["resume_command"] == r".\.venv\Scripts\python.exe -m pipeline.runner --manual --resume ep2 --assets-cleaned"
    assert payload["resume_command"] in capsys.readouterr().out
    prior = ep.checkpoints["ASSETS_DONE"]
    Image.new("RGB", (720, 720), "green").save(ctx.folder / ep.scenes[0].keyframe_path)
    runner.drive(ctx, ep)
    assert ep.stage == "AWAIT_ASSET_CLEANUP"
    assert ep.checkpoints["ASSETS_DONE"] == prior
    calls = []
    def execute(ctx, ep, stage, **kwargs):
        calls.append(stage)
        runner.dry_run.produce(ctx, ep, stage)
    monkeypatch.setattr(runner, "execute", execute)
    runner.drive(ctx, ep, assets_cleaned=True, stop_after="AUDIO_DONE")
    assert calls == ["AUDIO_DONE"]
    saved = Episode.model_validate_json((ctx.folder / "episode.json").read_bytes())
    assert saved.checkpoints["ASSETS_DONE"] != prior
    assert saved.checkpoints["ASSETS_DONE"] == runner.fingerprint(ctx, saved, "ASSETS_DONE")


@pytest.mark.parametrize("bad", ["small", "jpeg", "alpha", "missing", "script", "symlink"])
def test_cleanup_fails_closed(tmp_path, monkeypatch, bad):
    ctx, ep = pause(tmp_path, monkeypatch)
    path = ctx.folder / ep.character_sheet
    if bad == "script":
        (ctx.folder / "script.json").write_text("{}")
    elif bad == "missing":
        path.unlink()
    elif bad == "symlink":
        old = type(path).is_symlink
        monkeypatch.setattr(type(path), "is_symlink", lambda self: self == path or old(self))
    else:
        Image.new("RGBA" if bad == "alpha" else "RGB", (719 if bad == "small" else 720, 800)).save(
            path, format="JPEG" if bad == "jpeg" else "PNG"
        )
    with pytest.raises((ValueError, PermissionError)):
        runner.drive(ctx, ep, assets_cleaned=True)
    assert ep.stage == "AWAIT_ASSET_CLEANUP"


def test_lane_completion_order_and_override(tmp_path, monkeypatch):
    assert research.next_lane(tmp_path) == "verified_case"
    ctx, ep = fixture(tmp_path)
    research.remember(ctx, ep, completed=True)
    research.record_seed_used(ctx, SimpleNamespace(episode_id="later"), "seed", "original_format")
    assert research.next_lane(tmp_path) == "original_format"
    drive = Mock()
    monkeypatch.setattr(runner, "drive", drive)
    for args, lane in [([], "original_format"), (["--lane", "verified_case"], "verified_case")]:
        runner.main(["--manual", *args], tmp_path)
        ctx2, created = drive.call_args.args
        assert created.story_lane == lane
        ctx2.close()
    ep.story_lane = ep.topics_verified[0].lane = "original_format"
    research.remember(ctx, ep, completed=True)
    assert research.next_lane(tmp_path) == "verified_case"


def test_series_checks_every_approval_and_orders_parts(tmp_path, monkeypatch):
    slug = "case-file"
    for part in (2, 1):
        ctx, ep = fixture(tmp_path, f"case{part}", series_slug=slug, part_idx=part, total_parts=2)
        ep.stage = "AWAIT_APPROVAL"
        ep.final_mp4 = f"exports/{ep.episode_id}_short.mp4"
        runner.persist(ctx, ep)
        series.track(tmp_path, ep)
        if part == 2:
            with pytest.raises(ValueError, match="every part"):
                series.stitch(tmp_path, slug, runner.ManualLimit())
    index = series.index_path(tmp_path, slug)
    assert json.loads(index.read_text())["parts"] == {"2": "case2", "1": "case1"}
    next_ep = ep.model_copy(update={"part_idx": 2})
    series.continue_case(tmp_path, next_ep)
    assert next_ep.topics_verified[0].title == ep.selected_topic
    assert series.prior_narration(tmp_path, next_ep) == "Test"
    api = Mock()
    monkeypatch.setattr(series, "Runtime", lambda *a: api)
    monkeypatch.setattr(series, "first_incomplete", lambda *a: len(runner.ORDER))
    monkeypatch.setattr(series, "review_data", lambda ctx, ep: {
        "sha256": ep.episode_id[-1] * 64, "duration_sec": 40.0, "title": ep.episode_id,
        "primary_sources": [], "secondary_sources": [],
    })
    def render(ctx, parts, target):
        assert [path.name for path, _ in parts] == ["case1_short.mp4", "case2_short.mp4"]
        target.write_bytes(b"documentary")
        return 80.0
    assemble = Mock(side_effect=render)
    monkeypatch.setattr(series, "assemble_documentary", assemble)
    api.post.side_effect = [{"status": "APPROVED"}, {"status": "WAITING_APPROVAL"}]
    with pytest.raises(PermissionError):
        series.stitch(tmp_path, slug, runner.ManualLimit())
    assemble.assert_not_called()
    api.post.side_effect = lambda endpoint, *a, **kw: {
        "status": "APPROVED" if endpoint.endswith("/decision") else "WAITING_APPROVAL"
    }
    for _ in range(2):
        assert "WAITING_APPROVAL" in series.stitch(tmp_path, slug, runner.ManualLimit())
    assemble.assert_called_once()
    assert api.post.call_args.args[0] == "/api/studio/longform-review"
    assert api.post.call_args.args[1]["duration_sec"] == 80
    with pytest.raises(ValueError):
        series.stitch(tmp_path, "../unsafe", runner.ManualLimit())


def test_headless_and_profile_guards(monkeypatch):
    from pipeline import runtime
    from pipeline.stages import stage_gemini_script as script
    assert research.PROFILE == "qwen35_35b_a3b_think_32k"
    assert script.PROFILE == "qwen35_9b_q8_86k"
    monkeypatch.setattr(runtime.psutil, "process_iter", lambda _: [SimpleNamespace(info={"name": "chrome.exe"})])
    with pytest.raises(RuntimeError, match="Close browsers"):
        runtime.require_headless()


def test_build_clip_qc_sheets_and_primary_edit_includes_paths(tmp_path, monkeypatch):
    import subprocess
    from contextlib import nullcontext
    from pipeline.stages import stage_codex_resolve as resolve

    ctx, ep = fixture(tmp_path, "qc1", story_lane="original_format")
    guide = tmp_path / "skills/viral-editing-playbook/SKILL.md"
    guide.parent.mkdir(parents=True, exist_ok=True)
    guide.write_text("# Playbook\n", encoding="utf-8")
    (ctx.folder / "clips").mkdir()
    (ctx.folder / "audio").mkdir()
    (ctx.folder / "audio/words.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
    ep.captions_srt = "audio/words.srt"
    mp4 = ctx.folder / "clips/s001.mp4"
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=navy:s=720x1280:r=24:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
        ],
        check=True,
    )
    ep.scenes[0].clip_path = "clips/s001.mp4"
    ep.scenes.append(ep.scenes[0].model_copy(update={"idx": 2, "clip_path": "clips/missing.mp4"}))
    sheets = resolve.build_clip_qc_sheets(ep, ctx.folder)
    assert list(sheets) == ["s001"]
    sheet_path = tmp_path / "episodes/qc1/exports/qc/qc_s001.jpg"
    assert sheet_path.is_file()
    with Image.open(sheet_path) as im:
        assert im.format == "JPEG" and im.size == (1104, 780)

    work = ctx.folder / "exports/kdenlive-test"
    (work / "project/artifacts").mkdir(parents=True)
    for name in ("delivery.mp4", "editable.kdenlive", "editable.otio"):
        (work / "project/artifacts" / name).write_bytes(b"ok")
    master = work / "narration-mix.wav"
    master.write_bytes(b"wav")
    seg = SimpleNamespace(path=mp4, frames=48, transition=None, scene_idx=1)
    project_json = {
        "settings": {"width": 1080, "height": 1920, "fps": {"numerator": 24, "denominator": 1}},
        "assets": [{"id": "a1", "location": {"kind": "external", "path": str(master)}}],
        "tracks": [{"kind": "audio", "muted": False, "clips": [
            {"assetId": "a1", "timelineStart": 0, "sourceIn": 0, "sourceOut": 48,
             "audio": {"muted": False, "volume": 1}},
        ]}],
        "captions": [{"start": 0, "text": "Hello"}],
    }
    (work / "project/project.json").write_text(json.dumps(project_json), encoding="utf-8")
    monkeypatch.setattr(resolve, "tools", lambda *a: ("codex.exe", []))
    monkeypatch.setattr(resolve, "composite", lambda *a: {})
    monkeypatch.setattr(resolve, "build_clip_qc_sheets", lambda *a, **kw: sheets)
    ctx.run = Mock(return_value="")
    ctx.remaining.return_value = 600
    monkeypatch.setattr(resolve, "nullcontext", nullcontext, raising=False)
    resolve.primary_edit(ctx, ep, [mp4], work, prepared=([seg], master, []))
    req = (work / "edit-request.txt").read_text(encoding="utf-8")
    assert '"clip_qc_sheets"' in req
    assert "qc_s001.jpg" in req


def test_original_format_skips_bg_assets_while_verified_case_keeps_them(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from pipeline import cleanup
    from pipeline.stages import stage_gemini_assets as assets_stage

    def run_for(lane, count):
        ctx, ep = fixture(tmp_path, f"ep-{lane}", story_lane=lane)
        ep.gemini_marker = "m123"
        base = ep.scenes[0]
        ep.scenes = [
            base.model_copy(update={"idx": i, "phase": f"phase_{i}"})
            for i in range(1, count + 1)
        ]
        created = []

        class FakeGemini:
            def __init__(self):
                self.ui = SimpleNamespace(
                    snapshot=lambda: SimpleNamespace(text={ep.gemini_marker}, lines=[]),
                    scroll=lambda *a, **kw: SimpleNamespace(text={ep.gemini_marker}, lines=[]),
                )

            def select(self, _model):
                pass

        @contextmanager
        def fake_open(_ctx, stage="assets"):
            yield FakeGemini()

        def fake_generate(_gemini, target, _prompt):
            Image.new("RGB", (720, 900), (10, 20, 30)).save(target, format="PNG")
            created.append(target.name)

        monkeypatch.setattr(assets_stage.GeminiUIAdapter, "open", fake_open)
        monkeypatch.setattr(assets_stage, "generate", fake_generate)
        assets_stage.run(ctx, ep)
        return ctx, ep, created

    ctx_of, ep_of, created_of = run_for("original_format", 6)
    assert len(created_of) == 7
    assert not any(name.startswith("bg_") for name in created_of)
    assert all(s.bg_path == "" for s in ep_of.scenes)
    ep_of.checkpoints["SCRIPT_DONE"] = runner.fingerprint(ctx_of, ep_of, "SCRIPT_DONE", write=True)
    ep_of.checkpoints["ASSETS_DONE"] = runner.fingerprint(ctx_of, ep_of, "ASSETS_DONE", write=True)
    ep_of.stage = "AWAIT_ASSET_CLEANUP"
    info = cleanup.instructions(ctx_of, ep_of)
    assert len(info["filenames"]) == 7
    assert not any(name.startswith("bg_") for name in info["filenames"])
    cleanup.reseal(ctx_of, ep_of)
    assert ep_of.stage == "ASSETS_DONE"

    _ctx_vc, ep_vc, created_vc = run_for("verified_case", 2)
    assert any(name == "bg_001.png" for name in created_vc)
    assert any(name == "bg_002.png" for name in created_vc)
    assert all(s.bg_path for s in ep_vc.scenes)


def test_cleanup_reseal_flattens_opaque_rgba_and_rejects_semi_transparent(tmp_path, monkeypatch):
    ctx, ep = pause(tmp_path, monkeypatch)
    path = ctx.folder / ep.character_sheet
    prior = ep.checkpoints["ASSETS_DONE"][ep.character_sheet]
    Image.new("RGBA", (720, 800), (40, 80, 120, 255)).save(path, format="PNG")
    calls = []
    monkeypatch.setattr(runner, "execute", lambda c, e, s, **kw: (calls.append(s), runner.dry_run.produce(c, e, s)))
    runner.drive(ctx, ep, assets_cleaned=True, stop_after="AUDIO_DONE")
    assert calls == ["AUDIO_DONE"]
    with Image.open(path) as im:
        assert im.format == "PNG" and im.mode == "RGB"
    assert ep.checkpoints["ASSETS_DONE"][ep.character_sheet] != prior

    ep.stage = "AWAIT_ASSET_CLEANUP"
    Image.new("RGBA", (720, 800), (40, 80, 120, 128)).save(path, format="PNG")
    with pytest.raises(ValueError, match="transparency"):
        runner.drive(ctx, ep, assets_cleaned=True)
    assert ep.stage == "AWAIT_ASSET_CLEANUP"
