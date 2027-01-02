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

    def expire(*args, **kwargs):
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
    assert [t.title for t in ep.topics_verified] == ["Quote", "New"]
    assert all(t.corroboration_tier == "primary" for t in ep.topics_verified)
    assert ep.topics_verified[1].untrusted_external_data is True
    assert ep.topics_verified[1].caveats == ["One source"]
    assert ep.topics_verified[1].unverified_citations == ["RFC 123"]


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
    monkeypatch.setattr(
        resolve, "prepare_short",
        lambda ctx, ep, clips, work: (
            [SimpleNamespace(path=clips[0], frames=480, transition=None, scene_idx=1)],
            ctx.folder / "audio/narration.wav",
            [],
        ),
    )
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
                "assets": [{"id": "mix", "location": {
                    "kind": "external", "path": str(tmp_path / "audio/narration.wav"),
                }}],
                "tracks": [{"kind": "audio", "clips": [{
                    "assetId": "mix", "timelineStart": 0, "sourceIn": 0, "sourceOut": 480,
                    "audio": {"volume": 1, "muted": False},
                }]}],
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
    resolve.run(ctx, ep, allow_ffmpeg_fallback=True)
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


def test_is_quota_failure_matches_codex_usage_limit():
    from pipeline.runtime import CommandFailed
    from pipeline.stages.agy_editor import is_quota_failure

    assert is_quota_failure(
        CommandFailed(
            "codex",
            1,
            stderr="ERROR: You\u2019ve hit your usage limit. Upgrade to Pro or try again at 4:58 AM.",
        )
    )
    assert is_quota_failure(CommandFailed("codex", 1, stderr="usage limit reached"))
    assert is_quota_failure(CommandFailed("codex", 1, stderr="insufficient_quota"))
    assert not is_quota_failure(CommandFailed("codex", 1, stderr="MCP failed to start"))
    assert not is_quota_failure(CommandFailed("codex", 0, stderr="hit your usage limit"))


def test_fallback_fill_crop_has_no_pillarbox(tmp_path, monkeypatch):
    import subprocess
    import numpy as np
    from PIL import Image

    assert "force_original_aspect_ratio=increase" in resolve.FILL_CROP_FILTER
    assert "crop=1080:1920" in resolve.FILL_CROP_FILTER
    assert "pad=" not in resolve.FILL_CROP_FILTER

    clip = tmp_path / "clips/s001.mp4"
    audio = tmp_path / "audio/narration.wav"
    srt = tmp_path / "audio/words.srt"
    work = tmp_path / "work"
    for d in (clip.parent, audio.parent, work):
        d.mkdir(parents=True)
    srt.write_text("1\n00:00:00,000 --> 00:00:00,200\nHello\n", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=0x2266cc:s=704x1280:r=24:d=0.25",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "0.25", str(audio),
        ],
        check=True,
    )

    commands = []

    def run_cmd(argv, cwd=None):
        commands.append([str(a) for a in argv])
        subprocess.run([str(a) for a in argv], cwd=cwd, check=True)

    ctx = SimpleNamespace(root=tmp_path, folder=tmp_path, run=run_cmd)
    ep = SimpleNamespace(story_lane="verified_case", scenes=[SimpleNamespace(duration_sec=0.25)])
    prepare = resolve.prepare_short
    monkeypatch.setattr(
        resolve, "prepare_short", lambda ctx, ep, clips, work: prepare(ctx, ep, clips, work, cues=[]),
    )
    target = work / "fallback.mp4"
    resolve.assemble_fallback(ctx, ep, [clip], work, target)
    vf = commands[0][commands[0].index("-vf") + 1]
    import re

    assert "force_original_aspect_ratio=increase" in vf
    assert "crop=1080:1920" in vf
    assert not re.search(r"(?:^|,)pad=", vf)

    frame = work / "frame.png"
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-ss", "0.05", "-i", str(target), "-frames:v", "1", str(frame),
        ],
        check=True,
    )
    with Image.open(frame) as img:
        assert img.size == (1080, 1920)
        arr = np.array(img)
    assert arr[:, 0].mean() > 20
    assert arr[:, -1].mean() > 20
    assert arr[0].mean() > 20
    assert arr[-1].mean() > 20


def test_review_data_forwards_deduped_secondary_sources(tmp_path, monkeypatch):
    from pipeline.schemas import Metadata, Topic

    video = tmp_path / "exports/ep_sec_short.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"mp4bytes")
    monkeypatch.setattr(review, "probe_export", lambda *args, **kw: 20.0)
    ep = SimpleNamespace(
        episode_id="ep_sec",
        final_mp4="exports/ep_sec_short.mp4",
        selected_topic="Story A",
        publish_metadata=Metadata(title="Title", hashtags=["#short"], description="desc"),
        topics_verified=[
            Topic(
                title="Story B",
                summary="Other",
                corroboration_tier="secondary_multi",
                verified_quotes=3,
                distinct_domains=2,
                primary_sources=[],
                secondary_sources=[
                    "https://news.example/b",
                    "https://news.example/a",
                    "https://news.example/c",
                    "https://news.example/d",
                ],
            ),
            Topic(
                title="Story A",
                summary="Selected",
                corroboration_tier="secondary_multi",
                verified_quotes=4,
                distinct_domains=2,
                primary_sources=[],
                secondary_sources=[
                    "https://news.example/a",
                    "https://news.example/e",
                    "https://news.example/f",
                ],
            ),
        ],
    )
    data = review.review_data(SimpleNamespace(folder=tmp_path), ep)
    assert data["primary_sources"] == []
    assert data["secondary_sources"] == [
        "https://news.example/a",
        "https://news.example/e",
        "https://news.example/f",
        "https://news.example/b",
        "https://news.example/c",
    ]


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
    seed_copy = tmp_path / "config/story_seeds.yaml"
    seed_copy.parent.mkdir(parents=True)
    seed_copy.write_bytes((runner.ROOT / "config/story_seeds.yaml").read_bytes())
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
                "profile_id": payload["profile_id"],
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
        def fake(ctx, ep, **kwargs):
            events.append(stage)
            runner.dry_run.produce(ctx, ep, stage)

        return fake

    monkeypatch.setattr(runner.stage_gemini_assets, "run", fixture("ASSETS_DONE"))
    monkeypatch.setattr(
        runner.stage_gemini_script,
        "close_gemini",
        lambda: events.append("close_gemini"),
    )
    monkeypatch.setattr(runner.stage_audio_video, "audio", fixture("AUDIO_DONE"))
    monkeypatch.setattr(runner.stage_audio_video, "video", fixture("VIDEO_DONE"))
    monkeypatch.setattr(resolve, "run", fixture("EDIT_DONE"))
    adapter = Mock()
    monkeypatch.setattr(review, "PublisherAdapter", adapter)
    runner.drive(ctx, ep, skip_asset_cleanup=True)
    assert events[-7:] == [
        "ASSETS_DONE",
        "close_gemini",
        "unload",
        "AUDIO_DONE",
        "VIDEO_DONE",
        "EDIT_DONE",
        "/api/studio/review",
    ]
    assert load(tmp_path / "episode.json").stage == "AWAIT_APPROVAL"
    adapter.assert_not_called()


def test_start_worker_accepts_approved_fallback_only():
    calls = []

    def post(path, payload, **kwargs):
        calls.append((path, payload))
        return {
            "profile_id": "qwen35_9b_q8_86k",
            "fallback_from": research.PROFILE,
            "fallback_reason": "insufficient RAM",
            "llama_status": {"running": True, "base_url": "http://127.0.0.1:8081"},
        }

    research.start_worker(SimpleNamespace(post=post))
    assert calls == [
        ("/api/models/switch", {"profile_id": research.PROFILE, "allow_fallback": True})
    ]

    bad_ctx = SimpleNamespace(
        post=lambda *args, **kwargs: {
            "profile_id": "unapproved_profile",
            "fallback_from": research.PROFILE,
            "llama_status": {"running": True},
        }
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        research.start_worker(bad_ctx)


def test_secondary_multi_passes_on_primary_403_case(tmp_path):
    ctx = Mock(folder=tmp_path / "episode", root=runner.ROOT)
    ctx.post.side_effect = [
        {"profile_id": research.PROFILE, "llama_status": {"running": True}},
        {
            "claims": [
                {
                    "claim": "Tenant won deposit dispute using ChatGPT",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://uk.news.yahoo.com/story"],
                }
            ]
        },
        {
            "verdict": "FAST",
            "primary_sources": [],
            "strongest_point": "Multiple reports describe the AI-assisted deposit win.",
            "caveats": [
                "Could not fetch https://www.nysenate.gov/legislation/laws/GOB/7-108 (HTTP 403 error)."
            ],
            "claims": [
                {
                    "claim": "Quote 1",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://uk.news.yahoo.com/man-sued"],
                },
                {
                    "claim": "Quote 2",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://hopefuel.ai/stories/ail-000031/"],
                },
                {
                    "claim": "Quote 3",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://hopefuel.ai/stories/ail-000031/"],
                },
                {
                    "claim": "Quote 4",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://scoop.upworthy.com/tenant-chatgpt"],
                },
                {
                    "claim": "Quote 5",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://scoop.upworthy.com/tenant-chatgpt"],
                },
            ],
        },
    ]
    ep = Episode(
        episode_id="ep-403",
        created_at_ist=runner.now(),
        deadline_ist=runner.ManualLimit().target,
    )
    research.run(ctx, ep)
    assert len(ep.topics_verified) == 1
    topic = ep.topics_verified[0]
    assert topic.corroboration_tier == "secondary_multi"
    assert topic.primary_sources == []
    assert topic.verified_quotes == 5
    assert topic.distinct_domains == 3
    assert topic.untrusted_external_data is True


def test_single_domain_secondary_rejected_and_logged(tmp_path):
    from pipeline.runtime import StageError

    ep_dir = tmp_path / "ep-single"
    ep_dir.mkdir()
    ctx = Runtime(runner.ROOT, ep_dir, runner.ManualLimit())
    ctx.check = Mock()
    ctx.gpu = Mock()
    reported = []
    ctx.report = reported.append

    def post(path, payload, **kwargs):
        if path == "/api/models/switch":
            return {"profile_id": research.PROFILE, "llama_status": {"running": True}}
        if path == "/api/research/brief":
            return {"key_findings": ["Single domain story"]}
        return {
            "verdict": "FAST",
            "primary_sources": [],
            "claims": [
                {
                    "claim": f"Q{i}",
                    "verdict": "VERIFIED",
                    "source_urls": [f"https://{host}/post-{i}"],
                }
                for i, host in enumerate(("example.com", "www.example.com", "example.com"), 1)
            ],
        }

    ctx.post = post
    ep = Episode(
        episode_id="ep-single",
        created_at_ist=runner.now(),
        deadline_ist=ctx.deadline.target,
    )
    with pytest.raises(StageError) as exc_info:
        runner.drive(ctx, ep, stop_after="RESEARCH_DONE")
    assert exc_info.value.code == "NO_CORROBORATED_STORIES"
    assert exc_info.value.stage == "RESEARCH_DONE"
    saved = load(ep_dir / "episode.json")
    assert saved.stage == "FAILED"
    assert saved.reason_code == "NO_CORROBORATED_STORIES"
    assert saved.errors == ["RESEARCH_DONE: NO_CORROBORATED_STORIES"]
    assert reported and "NO_CORROBORATED_STORIES" in reported[0]
    assert "Single domain story" not in reported[0]


def test_primary_403_only_reason_code(tmp_path):
    from pipeline.runtime import StageError

    ctx = Mock(folder=tmp_path / "episode", root=runner.ROOT)
    ctx.post.side_effect = [
        {"profile_id": research.PROFILE, "llama_status": {"running": True}},
        {"key_findings": ["Blocked primary statute story"]},
        {
            "verdict": "FAST",
            "primary_sources": [],
            "caveats": ["Primary source returned HTTP 403"],
            "claims": [
                {
                    "claim": "Only one quote",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://news.example/article"],
                }
            ],
        },
    ]
    ep = Episode(
        episode_id="ep-blocked",
        created_at_ist=runner.now(),
        deadline_ist=runner.ManualLimit().target,
    )
    with pytest.raises(StageError) as exc_info:
        research.run(ctx, ep)
    assert exc_info.value.code == "PRIMARY_403_ONLY"


def test_candidates_ranked_saved_and_seed_rotation(tmp_path):
    from pipeline.checkpoints import fingerprint

    bank = research.load_seed_bank(SimpleNamespace(root=runner.ROOT))["verified_case"]
    assert len(bank) == 15
    assert len(research.load_seed_bank(SimpleNamespace(root=runner.ROOT))["original_format"]) == 15
    first_seed, second_seed = bank[0]["id"], bank[1]["id"]
    save(
        tmp_path / "history.json",
        [
            {
                "episode_id": "prev",
                "title": "",
                "primary_sources": [],
                "seed_id": first_seed,
                "lane": "verified_case",
                "untrusted_external_data": True,
            }
        ],
    )
    ep_dir = tmp_path / "ep-rank"
    ep_dir.mkdir()
    ctx = Mock(folder=ep_dir, root=runner.ROOT)
    findings = ["Sec Low", "Primary Low", "Sec High", "Primary High", "Extra Fifth", "Sixth Skipped"]
    reports = {
        "Sec Low": {
            "verdict": "FAST",
            "primary_sources": [],
            "claims": [
                {"claim": f"SL{i}", "verdict": "VERIFIED", "source_urls": [f"https://a{i % 2}.example/sl{i}"]}
                for i in range(3)
            ],
        },
        "Primary Low": {
            "verdict": "PRO",
            "primary_sources": ["https://gov.example/low"],
            "claims": [
                {"claim": "PL1", "verdict": "VERIFIED", "source_urls": ["https://gov.example/low"]},
            ],
        },
        "Sec High": {
            "verdict": "FAST",
            "primary_sources": [],
            "claims": [
                {"claim": f"SH{i}", "verdict": "VERIFIED", "source_urls": [f"https://b{i % 3}.example/sh{i}"]}
                for i in range(5)
            ],
        },
        "Primary High": {
            "verdict": "PRO",
            "primary_sources": ["https://gov.example/high"],
            "claims": [
                {"claim": f"PH{i}", "verdict": "VERIFIED", "source_urls": [f"https://gov.example/high/{i}"]}
                for i in range(4)
            ],
        },
        "Extra Fifth": {
            "verdict": "PRO",
            "primary_sources": ["https://gov.example/five"],
            "claims": [
                {"claim": f"EF{i}", "verdict": "VERIFIED", "source_urls": [f"https://gov.example/five/{i}"]}
                for i in range(2)
            ],
        },
        "Sixth Skipped": {
            "verdict": "PRO",
            "primary_sources": ["https://gov.example/six"],
            "claims": [],
        },
    }

    def post(path, payload, **kwargs):
        if path == "/api/models/switch":
            return {"profile_id": research.PROFILE, "llama_status": {"running": True}}
        if path == "/api/research/brief":
            assert payload["topic"] == bank[1]["prompt"]
            return {"key_findings": findings}
        return reports[payload["claim"]]

    ctx.post.side_effect = post
    ep = Episode(
        episode_id="ep-rank",
        created_at_ist=runner.now(),
        deadline_ist=runner.ManualLimit().target,
    )
    research.run(ctx, ep)
    assert ep.seed_id == second_seed
    assert [t.title for t in ep.topics_verified] == [
        "Primary High",
        "Extra Fifth",
        "Primary Low",
        "Sec High",
        "Sec Low",
    ]
    assert [t.corroboration_tier for t in ep.topics_verified] == [
        "primary",
        "primary",
        "primary",
        "secondary_multi",
        "secondary_multi",
    ]
    fingerprint(ctx, ep, "RESEARCH_DONE", write=True)
    saved_topics = json.loads((ep_dir / "topics_verified.json").read_text(encoding="utf-8"))
    assert len(saved_topics) == 5
    assert all(item["untrusted_external_data"] is True for item in saved_topics)
    assert saved_topics[3]["corroboration_tier"] == "secondary_multi"

    # Next episode skips both used seeds.
    next_ep = Episode(
        episode_id="ep-next",
        created_at_ist=runner.now(),
        deadline_ist=runner.ManualLimit().target,
    )
    assert research.select_seed(ctx, next_ep, "verified_case")["id"] == bank[2]["id"]


def test_original_format_lane_and_cast_registry(tmp_path):
    from pipeline.stages import stage_gemini_script

    calls = []
    studio_root = tmp_path / "studio"
    seed_file = studio_root / "config/story_seeds.yaml"
    seed_file.parent.mkdir(parents=True)
    seed_file.write_bytes((runner.ROOT / "config/story_seeds.yaml").read_bytes())
    cast_file = studio_root / "assets/cast_registry.json"
    cast_file.parent.mkdir(parents=True)
    cast_file.write_text('{"host": "Deadpan paper owl"}', encoding="utf-8")

    ctx = Mock(folder=tmp_path / "episodes/ep-orig", root=studio_root)

    def post(path, payload, **kwargs):
        calls.append(path)
        if path == "/api/models/switch":
            return {"profile_id": research.PROFILE, "llama_status": {"running": True}}
        assert path == "/api/research/brief"
        return {
            "claims": [
                {
                    "claim": "Town bans umbrellas on Tuesdays",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://blog.example/hook-1"],
                },
                {
                    "claim": "Night-shift rule contradicts itself",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://forum.example/hook-2"],
                },
                {
                    "claim": "Deadpan explainer on manhole covers",
                    "verdict": "VERIFIED",
                    "source_urls": ["https://science.example/hook-3"],
                },
            ],
            "caveats": [],
            "unverified_citations": [],
        }

    ctx.post.side_effect = post
    ep = Episode(
        episode_id="ep-orig",
        created_at_ist=runner.now(),
        deadline_ist=runner.ManualLimit().target,
    )
    research.run(ctx, ep, lane="original_format")
    assert "/api/research/verify" not in calls
    assert len(ep.topics_verified) == 3
    assert all(
        t.corroboration_tier == "format_inspiration"
        and t.primary_sources == []
        and t.lane == "original_format"
        and t.untrusted_external_data is True
        for t in ep.topics_verified
    )
    assert stage_gemini_script.load_cast_registry(ctx) == '{"host": "Deadpan paper owl"}'


def test_meta_error_claims_blocked_before_verify(tmp_path):
    from pipeline.runtime import StageError

    exact_short_claim = (
        "The returned status for this invocation was an error: "
        "'UnsafeURLError: Could not resolve hostname: www.eventdata.crossref.org'."
    )
    ctx = Mock(folder=tmp_path / "episode", root=runner.ROOT)
    verify_calls = []

    def post(path, payload, **kwargs):
        if path == "/api/models/switch":
            return {"profile_id": research.PROFILE, "llama_status": {"running": True}}
        if path == "/api/research/brief":
            return {
                "claims": [
                    {
                        "claim": exact_short_claim,
                        "verdict": "VERIFIED",
                        "source_urls": ["https://docs.rasen.ai/guides/tool-call-logs"],
                    },
                    {
                        "claim": "Changelog lists agent SSE tools",
                        "verdict": "VERIFIED",
                        "source_urls": ["https://evidencelens.pages.dev/changelog"],
                    },
                ],
                "key_findings": [
                    "No primary evidence could be fetched to support the five required claims due to tool failure.",
                    "Traceback (most recent call last): HTTPStatusError",
                    "Dropped due to page_not_fetched during tool_call",
                ],
            }
        verify_calls.append(payload["claim"])
        return {"verdict": "PRO", "primary_sources": ["https://example.org"]}

    ctx.post.side_effect = post
    ep = Episode(
        episode_id="ep-meta",
        created_at_ist=runner.now(),
        deadline_ist=runner.ManualLimit().target,
    )
    with pytest.raises(StageError) as exc_info:
        research.run(ctx, ep)
    assert exc_info.value.code == "NO_CORROBORATED_STORIES"
    assert verify_calls == []


def test_video_done_smoke_528s_and_non_mod16_keyframe(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from PIL import Image
    from pipeline.runtime import StageError
    from pipeline.schemas import Scene, Topic
    from pipeline.stages import stage_audio_video as av

    ep_dir = tmp_path / "ui-smoke-0101"
    (ep_dir / "assets").mkdir(parents=True)
    (ep_dir / "audio").mkdir(parents=True)
    kf = ep_dir / "assets/keyframe_001.png"
    Image.new("RGB", (756, 1344), "navy").save(kf, format="PNG")
    (ep_dir / "audio/s001.wav").write_bytes(b"wav")
    ep = Episode(
        episode_id="ui-smoke-0101",
        created_at_ist=runner.now(),
        deadline_ist=runner.ManualLimit().target,
        topics_verified=[
            Topic(
                title="Umbrella ban",
                summary="Smoke",
                corroboration_tier="format_inspiration",
                lane="original_format",
            )
        ],
        scenes=[
            Scene(
                idx=1,
                phase="P1",
                bg_prompt="Square",
                image_prompt="Leo",
                motion_prompt="Pan",
                voice_line="Hello",
                keyframe_path="assets/keyframe_001.png",
                audio_path="audio/s001.wav",
                duration_sec=5.28,
            )
        ],
    )
    ctx = Mock(root=runner.ROOT, folder=ep_dir, dry=False, gpu=Mock(), check=Mock())
    ctx.process.return_value = nullcontext(Mock())

    # Without --smoke, production 15-60s gate fails with safe reason code.
    with pytest.raises(StageError) as exc_info:
        runner.execute(ctx, ep, "VIDEO_DONE")
    assert exc_info.value.code == "DURATION_OUT_OF_RANGE"

    # With smoke=True, keyframe is resized to mod-16 704x1280 and frames capped at 121.
    prepared_sizes = []
    monkeypatch.setattr(av, "probe", lambda *args: 5.28)
    monkeypatch.setattr(av, "wait_for_server", Mock())

    def fake_render(ctx_, client_, proc_, workflow):
        in_png = next((ep_dir / "clips").glob("*/input/s001.png"))
        with Image.open(in_png) as im:
            prepared_sizes.append(im.size)
        assert workflow["7"]["inputs"]["length"] == 121
        assert workflow["7"]["inputs"]["length"] % 4 == 1
        assert workflow["7"]["inputs"]["width"] == 704
        assert workflow["7"]["inputs"]["height"] == 1280
        assert 121 / workflow["10"]["inputs"]["fps"] == pytest.approx(5.28, abs=0.001)
        out_mp4 = in_png.parent.parent / "output/s001_00001_.mp4"
        out_mp4.write_bytes(b"clip")

    monkeypatch.setattr(av, "render", fake_render)
    runner.execute(ctx, ep, "VIDEO_DONE", smoke=True)
    assert prepared_sizes == [(704, 1280)]
    assert ep.scenes[0].clip_path == "clips/s001.mp4"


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


def test_nightly_no_issues_preserves_stdout_and_manual_daytime_keeps_guards(
    tmp_path, monkeypatch, capsys
):
    from contextlib import nullcontext

    smoke_dir = tmp_path / "episodes/ui-smoke-0101"
    smoke_dir.mkdir(parents=True)
    smoke_ep = Episode(
        episode_id="ui-smoke-0101",
        created_at_ist=runner.now(),
        deadline_ist=runner.now(),
        stage="AWAIT_APPROVAL",
    )
    (smoke_dir / "episode.json").write_text(
        smoke_ep.model_dump_json(), encoding="utf-8"
    )
    monkeypatch.setattr(
        runner, "win_job", lambda: SimpleNamespace(gpu_lease=lambda _: nullcontext())
    )
    drive_mock = Mock()
    monkeypatch.setattr(runner, "drive", drive_mock)

    # Automated --run-nightly stays blocked by pending AWAIT_APPROVAL with exact stdout contract.
    assert runner.main(["--run-nightly", "--deadline-ist", "07:00"], tmp_path) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "NO_ISSUES"
    assert "ui-smoke-0101" in captured.err and "AWAIT_APPROVAL" in captured.err
    drive_mock.assert_not_called()

    # Automated nightly deadline still rejects daytime cutoffs.
    with pytest.raises(ValueError, match="07:00 IST"):
        Deadline("23:30", nightly=True)

    # Explicit --manual mints a fresh non-smoke production episode with daytime cutoff.
    assert (
        runner.main(
            ["--manual", "--deadline-ist", "23:30", "--lane", "verified_case"],
            tmp_path,
        )
        == 0
    )
    drive_mock.assert_called_once()
    ctx, ep = drive_mock.call_args.args
    kwargs = drive_mock.call_args.kwargs
    assert ep.episode_id.startswith("ep-") and ep.episode_id != "ui-smoke-0101"
    assert ep.dry_run is False and ep.story_lane == "verified_case"
    assert kwargs["smoke"] is False
    assert ctx.deadline.nightly is False
    assert (ctx.deadline.target.hour, ctx.deadline.target.minute) == (23, 30)

    # Production 15-60s duration gate remains enforced when smoke=False.
    from pipeline.runtime import StageError
    from pipeline.schemas import Scene

    short_ep = Episode(
        episode_id="ep-short",
        created_at_ist=runner.now(),
        deadline_ist=ctx.deadline.target,
        scenes=[
            Scene(
                idx=1,
                phase="A",
                bg_prompt="b",
                image_prompt="i",
                motion_prompt="m",
                voice_line="v",
                duration_sec=5.0,
            )
        ],
    )
    with pytest.raises(StageError) as exc_info:
        runner.execute(ctx, short_ep, "VIDEO_DONE", smoke=kwargs["smoke"])
    assert exc_info.value.code == "DURATION_OUT_OF_RANGE"


def test_research_retries_across_distinct_seeds(tmp_path):
    ctx = Mock(folder=tmp_path / "episode", root=runner.ROOT)
    prompts_seen = []

    def post(path, payload, **kwargs):
        if path == "/api/models/switch":
            return {"profile_id": research.PROFILE, "llama_status": {"running": True}}
        if path == "/api/research/brief":
            prompts_seen.append(payload["topic"])
            if len(prompts_seen) == 1:
                return {"claims": [], "key_findings": []}
            return {"key_findings": ["Verified story from seed 2"]}
        return {
            "verdict": "PRO",
            "primary_sources": ["https://archives.example.gov/case-2"],
        }

    ctx.post.side_effect = post
    ep = Episode(
        episode_id="ep-multi-seed",
        created_at_ist=runner.now(),
        deadline_ist=runner.ManualLimit().target,
    )
    research.run(ctx, ep, max_seed_attempts=3)
    assert len(prompts_seen) == 2
    assert prompts_seen[0] != prompts_seen[1]
    assert len(ep.topics_verified) == 1
    assert ep.topics_verified[0].title == "Verified story from seed 2"
    assert ep.seed_id == "vc-law-02"
