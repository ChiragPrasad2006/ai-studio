import json
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from pipeline import runner, gpu_mutex
from pipeline.deadline import Deadline, Cutoff, IST
from pipeline.runtime import Runtime, save
from pipeline.schemas import Episode
from pipeline.stages import stage_codex_resolve as resolve, stage_research as research
from pipeline.stages import stage_review_publish as review
from scripts.episode_gate import gate
from scripts.register_nightly_job import register


def load(path):
    return Episode.model_validate_json(path.read_bytes())


def test_dry_run_and_crash_resume(tmp_path, monkeypatch):
    fail_at = "AUDIO_DONE"
    calls = []
    produce = runner.dry_run.produce

    def crash(ctx, ep, stage):
        calls.append(stage)
        if stage == fail_at:
            raise RuntimeError("Simulated failure")
        produce(ctx, ep, stage)

    monkeypatch.setattr(runner.dry_run, "produce", crash)
    with pytest.raises(RuntimeError):
        runner.main(["--run-nightly", "--dry-run"], tmp_path)
    (path,) = (tmp_path / "episodes").glob("*/episode.json")
    ep = load(path)
    assert ep.stage == "FAILED"
    args = ["--resume", ep.episode_id, "--dry-run"]
    fail_at = None
    calls.clear()
    runner.main([*args, "--stop-after", "AUDIO_DONE"], tmp_path)
    assert calls == ["AUDIO_DONE"]
    # Same size corruption is detected. Regenerate the affected stage and descendants.
    (path.parent / "audio/words.srt").write_text(
        "X" * (path.parent / "audio/words.srt").stat().st_size
    )
    calls.clear()
    runner.main(args, tmp_path)
    assert calls == ["AUDIO_DONE", "VIDEO_DONE", "EDIT_DONE"]
    ep = load(path)
    assert ep.stage == "AWAIT_APPROVAL" and 15 <= ep.duration_sec <= 60
    assert (path.parent / ep.final_mp4).stat().st_size
    assert set(ep.checkpoints) == set(runner.ORDER)
    assert gate(tmp_path) != "NO_ISSUES"
    with pytest.raises(PermissionError):
        runner.main(["--publish", ep.episode_id, "--platform", "youtube"], tmp_path)


def test_deadline_and_release(tmp_path, monkeypatch):
    clock = [datetime(2026, 12, 31, 6, 59, 59, tzinfo=IST)]
    deadline = Deadline(current=lambda: clock[0])
    assert deadline.remaining() == 1
    ctx = Runtime(tmp_path, tmp_path, deadline, dry=True)
    ep = Episode(
        episode_id=tmp_path.name,
        created_at_ist=clock[0],
        deadline_ist=deadline.target,
        dry_run=True,
    )
    ctx.report = Mock()
    lease = ctx.gpu.lease = Mock()

    def expire(*args):
        clock[0] = deadline.target
        ctx.check()

    monkeypatch.setattr(runner, "execute", expire)
    runner.drive(ctx, ep)
    assert load(tmp_path / "episode.json").stage == "PAUSED_DEADLINE"
    lease.close.assert_called_once()
    ctx.report.assert_called_once()
    with pytest.raises(Cutoff):
        deadline.remaining()
    with pytest.raises(ValueError):
        Deadline("07:01")


def test_strict_state():
    with pytest.raises(ValidationError):
        Episode(
            episode_id="../unsafe",
            created_at_ist=runner.now(),
            deadline_ist=runner.now(),
            stage="approved",
        )


@pytest.mark.parametrize(
    "available,busy,ok",
    [
        (6999, False, False),
        (7167, False, False),
        (7168, False, True),
        (8000, True, False),
    ],
)
def test_gpu_mutex_blocks_wan(monkeypatch, available, busy, ok):
    nv = Mock()
    nv.nvmlDeviceGetMemoryInfo.return_value.free = available * 1024**2
    monkeypatch.setattr(gpu_mutex, "pynvml", nv)
    monkeypatch.setattr(
        gpu_mutex, "engines", lambda: ["llama-server.exe"] if busy else []
    )
    gpu = gpu_mutex.GpuMutex(Mock())
    if ok:
        gpu.wait_free(timeout=0)
    else:
        with pytest.raises(RuntimeError):
            gpu.wait_free(timeout=0)
    if not busy:
        nv.nvmlShutdown.assert_called_once()


def test_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.episode_gate.shutil.disk_usage",
        lambda root: SimpleNamespace(free=11 * 1024**3),
    )
    path = tmp_path / "episodes/old/episode.json"

    def state(stage):
        save(
            path,
            {
                "stage": stage,
                "episode_id": "old",
                "created_at_ist": "2026-12-31T02:00:00+05:30",
            },
        )

    state("AWAIT_APPROVAL")
    assert gate(tmp_path, "2027-01-01") == "NO_ISSUES"
    state("PUBLISHED")
    assert gate(tmp_path, "2026-12-31") == "NO_ISSUES"
    assert json.loads(gate(tmp_path, "2027-01-01"))["episode_id"] == "short-2027-01-01"
    state("PAUSED_DEADLINE")
    assert json.loads(gate(tmp_path, "2027-01-01"))["episode_id"] == "old"
    monkeypatch.setattr(
        "scripts.episode_gate.shutil.disk_usage",
        lambda root: SimpleNamespace(free=9 * 1024**3),
    )
    assert gate(tmp_path, "2027-01-01") == "NO_ISSUES"


@pytest.mark.parametrize("status", ["WAITING_APPROVAL", "REJECTED", "approved", None])
def test_publish_requires_explicit_approval(monkeypatch, status, tmp_path):
    adapter = Mock()
    monkeypatch.setattr(review, "PublisherAdapter", adapter)
    monkeypatch.setattr(review, "review_data", lambda *_: {})
    ctx = Mock(dry=False, folder=tmp_path)
    ctx.post.return_value = {"status": status}
    ep = Mock(dry_run=False, stage="AWAIT_APPROVAL")
    if status == "REJECTED":
        review.publish(ctx, ep, "youtube")
        assert ep.stage == "REJECTED"
    else:
        with pytest.raises(PermissionError):
            review.publish(ctx, ep, "instagram")
    adapter.assert_not_called()


def test_ambiguous_publish_never_replayed(tmp_path, monkeypatch):
    adapter = Mock()
    monkeypatch.setattr(review, "PublisherAdapter", adapter)
    monkeypatch.setattr(review, "review_data", lambda *_: {"sha256": "a" * 64})
    ctx = Mock(dry=False, folder=tmp_path)
    ctx.post.return_value = {"status": "APPROVED"}
    ep = Episode(
        episode_id="short",
        created_at_ist=runner.now(),
        deadline_ist=runner.now(),
        stage="AWAIT_APPROVAL",
    )

    def interrupted(*args, before_click):
        before_click()
        raise RuntimeError("uncertain")

    adapter.return_value.publish.side_effect = interrupted
    with pytest.raises(RuntimeError):
        review.publish(ctx, ep, "youtube")
    with pytest.raises(PermissionError):
        review.publish(ctx, load(tmp_path / "episode.json"), "youtube")
    adapter.return_value.publish.assert_called_once()


def test_research_primary_verification_and_history(tmp_path):
    ctx = Mock(folder=tmp_path / "episode")
    save(
        tmp_path / "history.json",
        [{"title": "Old", "episode_id": "previous", "primary_sources": []}],
    )
    ctx.post.side_effect = [
        {"profile_id": research.PROFILE, "llama_status": {"running": True}},
        {"key_findings": ["Old", "New", "Unsupported", "Fast"]},
        {
            "verdict": "PRO",
            "primary_sources": ["https://example.org"],
            "caveats": ["One source"],
            "unverified_citations": ["RFC 123"],
        },
        {"verdict": "CON", "primary_sources": ["https://example.com"]},
        {
            "verdict": "FAST",
            "primary_sources": ["https://example.net"],
            "claims": [
                {
                    "verdict": "VERIFIED",
                    "source_urls": ["https://example.net"],
                    "claim": "Quote",
                }
            ],
        },
    ]
    ep = SimpleNamespace(episode_id="ep")
    research.run(ctx, ep)
    assert [t.title for t in ep.topics_verified] == ["New", "Quote"]
    assert ep.topics_verified[0].untrusted_external_data is True
    assert ep.topics_verified[0].caveats == ["One source"]
    assert ep.topics_verified[0].unverified_citations == ["RFC 123"]


@pytest.mark.parametrize("route", ["codex", "timeout", "nonquota", "helium", "double_failure"])
def test_kdenlive_editor_failover(tmp_path, monkeypatch, route):
    from pipeline.runtime import CommandFailed
    from pipeline.stages import agy_editor

    root = tmp_path / "studio"
    guide = root / "skills/viral-editing-playbook/SKILL.md"
    guide.parent.mkdir(parents=True)
    guide.write_text("Editing instructions", encoding="utf-8")
    ctx = Mock(folder=tmp_path, root=root)
    home = tmp_path / "home"
    config = home / ".gemini/config/mcp_config.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"mcpServers": {
        "kdenlive": {
            "args": ["cli.js", "--root", str(root), "--client-id", "codex-astra"],
            "enabledTools": agy_editor.KDENLIVE_TOOLS,
        },
        "photocraft": {
            "args": ["mcp", "--headless", "--automation-read-root", str(root), "--automation-write-root", str(root)],
            "enabledTools": agy_editor.PHOTOCRAFT_TOOLS,
        },
        "unrelated": {},
    }}), encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(agy_editor, "agy_binary", lambda: "agy")
    seen = []
    prompt = []
    ctx.remaining.return_value = 800
    for name in ("clips/s001.mp4", "audio/narration.wav", "audio/words.srt"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
    monkeypatch.setattr(resolve, "tools", lambda root, episode: ("codex", []))
    ep = SimpleNamespace(
        episode_id="clip",
        scenes=[SimpleNamespace(clip_path="clips/s001.mp4", duration_sec=20)],
        captions_srt="audio/words.srt",
    )

    def artifacts():
        (folder,) = (tmp_path / "exports").glob("kdenlive-*")
        project = folder / "project"
        outputs = project / "artifacts"
        outputs.mkdir(parents=True)
        (project / "project.json").write_text(
            json.dumps({
                "captions": [{"start": 0, "text": "Hello"}],
                "settings": {"width": 1080, "height": 1920, "fps": {"numerator": 24, "denominator": 1}},
            }), encoding="utf-8"
        )
        for name in ("delivery.mp4", "editable.kdenlive", "editable.otio"):
            (outputs / name).write_bytes(b"artifact")

    def invoke(args, **kwargs):
        seen.append(args[0])
        if args[0] == "codex":
            assert args[args.index("--effort") + 1] == "medium"
            assert "gpt-6.3-astra" in args and kwargs["timeout"] == 680
            prompt.append(kwargs["stdin"].read_text(encoding="utf-8"))
            if route == "timeout":
                raise TimeoutError
            if route == "nonquota":
                raise CommandFailed("codex", 1, stderr="MCP failed to start")
            if route in {"helium", "double_failure"}:
                raise CommandFailed("codex", 1, stderr="429 Too Many Requests")
            artifacts()
        elif args[:2] == ["agy", "models"]:
            return "gemini-helium-verified-test\tGemini Helium (High)"
        elif args[:3] == ["agy", "mcp", "list"]:
            return "unrelated stdio enabled"
        elif args[:2] == ["agy", "-p"]:
            assert args[2] == prompt[0]
            assert args[args.index("--model") + 1] == "gemini-helium-verified-test"
            assert "--sandbox" in args and "--dangerously-skip-permissions" not in args
            settings = json.loads(args[args.index("--settings") + 1])
            assert "mcp(unrelated/*)" in settings["permissions"]["deny"]
            if route == "double_failure":
                return '{"status":"ERROR"}'
            artifacts()
            return '{"status":"SUCCESS"}'
        elif args[0] == "ffmpeg":
            args[-1].write_bytes(b"mp4")
        else:
            return json.dumps(
                {
                    "format": {"duration": "20"},
                    "streams": [
                        {"codec_type": "video", "width": 1080, "height": 1920},
                        {"codec_type": "audio"},
                    ],
                }
            )

    ctx.run.side_effect = invoke
    resolve.run(ctx, ep)
    assert ep.duration_sec == 20 and ctx.gpu.wait_free.call_count >= 2
    (receipt,) = (tmp_path / "exports").glob("*/edit-result.json")
    backend = {
        "codex": "codex_astra", "helium": "antigravity_helium",
        "timeout": "ffmpeg", "nonquota": "ffmpeg", "double_failure": "ffmpeg",
    }[route]
    assert json.loads(receipt.read_bytes())["editor_backend"] == ep.editor_backend == backend
    assert ("agy" in seen) == (route in {"helium", "double_failure"})
    ctx.run.side_effect = lambda *args, **kw: (
        '{"format":{"duration":"20"},"streams":[]}'
    )
    with pytest.raises(ValueError):
        resolve.probe_export(ctx, tmp_path / ep.final_mp4)


def test_register_pinned_and_paused():
    import hashlib

    client = Mock()

    def response(payload):
        reply = Mock()
        reply.raise_for_status.return_value.json.return_value = payload
        return reply

    state = {"jobs": []}

    def post(url, json):
        if url == "/api/projects":
            return response({"id": "project"})
        row = {
            **json,
            "id": "job",
            "gate_sha256": hashlib.sha256(
                (runner.ROOT / "scripts/episode_gate.py").read_bytes()
            ).hexdigest(),
        }
        state["jobs"].append(row)
        return response(row)

    client.post.side_effect = post
    client.get.return_value = response(state)
    client.patch.side_effect = lambda url, json: response({**state["jobs"][0], **json})
    first = register(client)
    assert register(client) == first
    assert len(state["jobs"]) == 1 and first["status"] == "paused"
    assert first["trigger_config"] == {"cron": "30 20 * * *"}
    assert first["timeout_minutes"] == 300 and not first["allow_memory"]
    assert first["permissions"]["use_worktree"] is False


def test_emergency_stop_refuses_process_and_network(tmp_path, monkeypatch):
    ctx = Runtime(tmp_path, tmp_path, runner.ManualLimit())
    ctx.client = Mock()
    ctx.client.get.return_value.raise_for_status.return_value.json.return_value = {
        "stopped": True,
        "discord": True,
    }
    api = Mock()
    monkeypatch.setattr("pipeline.runtime.win_job", lambda: api)
    with pytest.raises(RuntimeError, match="Operator stop"):
        ctx.run(["ffprobe", "-version"])
    with pytest.raises(RuntimeError, match="Operator stop"):
        ctx.post("/api/models/switch", {})
    ctx.client.post.assert_not_called()
    api.spawn_suspended.assert_not_called()
    ctx.close()


def test_unload_acquires_lease_before_nvml(tmp_path, monkeypatch):
    ctx = Mock()
    api = Mock()
    monkeypatch.setattr("pipeline.runtime.win_job", lambda: api)
    gpu = gpu_mutex.GpuMutex(ctx)
    gpu.wait_free = Mock()
    gpu.release_llm()
    api.gpu_lease.assert_called_once()
    ctx.post.assert_called_once_with("/api/models/unload", {})
    gpu.wait_free.assert_called_once()
    gpu.close()
    api.gpu_lease.return_value.close.assert_called_once()


def test_live_contract_with_offline_adapters(tmp_path, monkeypatch):
    """Exercise dispatch, UI parsing, release order and review across one episode."""
    ctx = Runtime(tmp_path, tmp_path, runner.ManualLimit())
    ctx.check = Mock()
    ctx.gpu = Mock()
    events = []
    ctx.gpu.release_llm.side_effect = lambda: events.append("unload")
    ep = Episode(
        episode_id=tmp_path.name,
        created_at_ist=runner.now(),
        deadline_ist=ctx.deadline.target,
    )

    def post(path, payload, **kwargs):
        events.append(path)
        if path == "/api/models/switch":
            return {
                "profile_id": research.PROFILE,
                "llama_status": {"running": True, "base_url": "http://127.0.0.1:8081"},
            }
        if path == "/api/research/brief":
            return {"key_findings": ["A story"]}
        if path == "/api/research/verify":
            return {"verdict": "PRO", "primary_sources": ["https://example.org/source"]}
        assert (
            path == "/api/studio/review" and payload["untrusted_external_data"] is True
        )
        return {"status": "WAITING_APPROVAL"}

    ctx.post = post

    def script(prompt):
        marker = prompt.split("literal marker ")[1].split()[0]
        return (
            marker
            + "\n"
            + json.dumps(
                {
                    "selected_topic": "A story",
                    "characters": ["Ada"],
                    "scenes": [
                        {
                            "idx": 1,
                            "phase": "A",
                            "bg_prompt": "Room",
                            "image_prompt": "Door",
                            "motion_prompt": "Pan",
                            "voice_line": "Hello",
                        }
                    ],
                    "publish_metadata": {"title": "Title", "hashtags": ["#Short"]},
                }
            )
        )

    monkeypatch.setattr(
        runner.stage_gemini_script.GeminiUIAdapter,
        "open",
        lambda ctx: nullcontext(SimpleNamespace(script=script)),
    )

    def fixture(stage):
        def fake(ctx, ep):
            events.append(stage)
            runner.dry_run.produce(ctx, ep, stage)

        return fake

    monkeypatch.setattr(runner.stage_gemini_assets, "run", fixture("ASSETS_DONE"))
    monkeypatch.setattr(runner.stage_audio_video, "audio", fixture("AUDIO_DONE"))
    monkeypatch.setattr(runner.stage_audio_video, "video", fixture("VIDEO_DONE"))
    monkeypatch.setattr(resolve, "run", fixture("EDIT_DONE"))
    adapter = Mock()
    monkeypatch.setattr(review, "PublisherAdapter", adapter)
    runner.drive(ctx, ep)
    assert events[-6:] == [
        "ASSETS_DONE",
        "unload",
        "AUDIO_DONE",
        "VIDEO_DONE",
        "EDIT_DONE",
        "/api/studio/review",
    ]
    assert load(tmp_path / "episode.json").stage == "AWAIT_APPROVAL"
    adapter.assert_not_called()


def test_resolve_facade_limits_actions_to_owned_project(tmp_path):
    from pipeline.resolve_mcp import Session

    server = Mock()
    session = Session(server, tmp_path / "exports" / "resolve-1")
    session.out.mkdir(parents=True)
    status = {
        "running": True,
        "instances": 1,
        "headless": True,
        "scripting_connected": False,
        "database_attached": None,
    }
    server.resolve_control.return_value = status
    session.call("resolve_control", "runtime_mode", {})
    with pytest.raises(PermissionError):
        session.call("project_manager", "create", {})
    status.update(scripting_connected=True, database_attached=True)
    session.call("resolve_control", "runtime_mode", {})
    server.project_manager.return_value = {"name": session.project, "success": True}
    session.call("project_manager", "create", {"name": "untrusted"})
    server.project_manager.assert_called_with("create", {"name": "Short-resolve-1"})
    with pytest.raises(PermissionError):
        session.call("project_manager", "delete", {})
    file = tmp_path / "unrelated.wav"
    file.touch()
    with pytest.raises(PermissionError):
        session.call("media_pool", "safe_import_media", {"paths": [str(file)]})
    session.call("render", "prepare_render_job", {"codec": "H264", "target_dir": "C:/"})
    assert server.render.call_args.args[1]["target_dir"] == str(session.out)
    server.project_manager.return_value = {"name": "different"}
    with pytest.raises(PermissionError):
        session.call("resolve_control", "quit", {})
