import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pipeline.assembly import (
    FILL_CROP_FILTER, OMNI_DELOGO_FILTER, _usable_ranges,
    chunk_caption_words, dedupe_whisper_echoes, normalize_transition,
    omni_delogo_for, sanitize_trim_segments, trim_narration_and_map,
    write_kinetic_ass,
)
from pipeline.stages import stage_codex_resolve as resolve


class FakeCtx:
    def __init__(self, root):
        self.root = self.folder = root
        self.gpu = Mock()
        self.dry = True
        self.commands = []

    def check(self):
        pass

    def remaining(self):
        return 600

    def run(self, argv, *, cwd=None, stdin=None, timeout=60):
        cmd = [str(x) for x in argv]
        self.commands.append(cmd)
        if cmd[0] in {"ffmpeg", "ffprobe"}:
            return subprocess.run(
                cmd, cwd=cwd, timeout=timeout, check=True, capture_output=True, text=True,
            ).stdout
        return ""


def test_omni_delogo_only_applies_to_720x1280():
    assert omni_delogo_for(720, 1280) == OMNI_DELOGO_FILTER
    assert omni_delogo_for(704, 1280) == ""
    assert omni_delogo_for(144, 256) == ""
    assert "force_original_aspect_ratio=increase,crop=1080:1920" == FILL_CROP_FILTER.split("1920:")[1]


def test_usable_ranges_cuts_defect_window():
    ranges = _usable_ranges(10.0, 0.0, ((1.5, 4.0),))
    assert ranges == [(0.0, 1.5), (4.0, 10.0)]
    # 0.5..1.5 is exactly 1.0s (>= 1.0s min_segment_sec), so it stays kept.
    merged = _usable_ranges(10.0, 0.5, ((1.5, 2.5), (2.52, 4.0)))
    assert merged == [(0.5, 1.5), (4.0, 10.0)]


def test_sanitize_trim_segments_eliminates_sub_second_slivers():
    # Scene 2 exact case: [0.5, 4.8] leaves a 0.5s leading sliver -> expands to [0.0, 4.8].
    trims, kept = sanitize_trim_segments(10.0, [[0.5, 4.8]], min_segment_sec=1.0)
    assert trims == [(0.0, 4.8)]
    assert kept == [(4.8, 10.0)]
    # Trailing sliver 0.6s (< 1.0s) -> swallowed to [1.0, 10.0].
    trims2, kept2 = sanitize_trim_segments(10.0, [[1.0, 9.4]], min_segment_sec=1.0)
    assert trims2 == [(1.0, 10.0)]
    assert kept2 == [(0.0, 1.0)]
    assert normalize_transition("dissolve") == "fadeblack"
    assert normalize_transition("fade") == "fade"


def test_stage5_fails_closed_without_ffmpeg_fallback(tmp_path, monkeypatch):
    ctx = FakeCtx(tmp_path)
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips/s001.mp4").write_bytes(b"clip")
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio/narration.wav").write_bytes(b"wav")
    (tmp_path / "audio/words.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
    monkeypatch.setattr(resolve, "prepare_short", lambda c, e, cl, w: ([], tmp_path / "audio/narration.wav", []))
    monkeypatch.setattr(resolve, "primary_edit", Mock(side_effect=RuntimeError("Kdenlive down")))
    fallback_spy = Mock()
    monkeypatch.setattr(resolve, "assemble_fallback", fallback_spy)
    ep = SimpleNamespace(
        episode_id="ep-fail", story_lane="original_format", captions_srt="audio/words.srt",
        scenes=[SimpleNamespace(idx=1, clip_path="clips/s001.mp4", duration_sec=20.0)],
    )
    with pytest.raises(RuntimeError, match="Kdenlive down"):
        resolve.run(ctx, ep)
    fallback_spy.assert_not_called()
    (receipt,) = (tmp_path / "exports").glob("*/edit-result.json")
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert data["editor_backend"] == "failed"
    assert data["ffmpeg_fallback_allowed"] is False


def test_sfx_prefers_cached_cc0_over_procedural(tmp_path, monkeypatch):
    import hashlib
    from pipeline import sfx_library as sfx

    cache = tmp_path / "assets/sfx_cache"
    cache.mkdir(parents=True)
    wav = cache / "metal_clang.wav"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.6",
        "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(wav),
    ], check=True)
    sha = hashlib.sha256(wav.read_bytes()).hexdigest()
    (cache / "licenses.json").write_text(json.dumps({
        "metal_clang": {
            "source": "https://upload.wikimedia.org/wikipedia/commons/a/ab/Metal.ogg",
            "source_kind": "cc0_cached",
            "license": "Public Domain",
            "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
            "metadata": {
                "LicenseShortName": {"value": "Public domain"},
                "Copyrighted": {"value": "False"},
                "AttributionRequired": {"value": "false"},
                "Restrictions": {"value": ""},
            },
            "sha256": sha,
        }
    }), encoding="utf-8")
    ctx = FakeCtx(tmp_path)
    monkeypatch.setattr(sfx, "render", Mock(side_effect=AssertionError("Must not invoke procedural synth")))
    assert sfx.sound(ctx, "metal_clang", 0) == wav


def test_whisper_echo_dedupe_and_kinetic_caption_chunking(tmp_path):
    words = [
        {"word": "In", "start": 0.0, "end": 0.12, "probability": 0.95},
        {"word": "this", "start": 0.12, "end": 0.26, "probability": 0.99},
        {"word": "town,", "start": 0.26, "end": 0.62, "probability": 0.99},
        {"word": "the", "start": 0.86, "end": 0.94, "probability": 0.97},
        {"word": "clock", "start": 0.94, "end": 1.22, "probability": 0.95},
        {"word": "is", "start": 1.22, "end": 1.36, "probability": 0.99},
        {"word": "seven", "start": 1.36, "end": 1.65, "probability": 0.92},
        {"word": "minutes", "start": 1.65, "end": 1.95, "probability": 0.99},
        {"word": "fast", "start": 1.95, "end": 2.30, "probability": 0.99},
        {"word": "for", "start": 2.30, "end": 2.45, "probability": 0.98},
        {"word": "thirty", "start": 2.45, "end": 2.70, "probability": 0.90},
        {"word": "-one", "start": 2.70, "end": 2.95, "probability": 0.92},
        {"word": "years.", "start": 2.95, "end": 3.30, "probability": 0.99},
        {"word": "years.", "start": 3.30, "end": 3.36, "probability": 0.02},
        {"word": "Massive", "start": 3.80, "end": 4.10, "probability": 0.99},
        {"word": "footsteps.", "start": 4.10, "end": 4.60, "probability": 0.99},
    ]
    deduped = dedupe_whisper_echoes(words)
    assert [w["word"] for w in deduped].count("years.") == 1

    chunks = chunk_caption_words(words)
    texts = [" ".join(w["word"] for w in c) for c in chunks]
    assert all(1 <= len(c) <= 4 for c in chunks)
    # Never leave lone stop word chunks.
    assert all(t.lower() not in {"the", "and", "to", "a", "for", "is"} for t in texts)
    assert any("thirty-one" in t for t in texts)

    ass_path = write_kinetic_ass(words, tmp_path / "captions.ass", lane="original_format")
    content = ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in content and "PlayResY: 1920" in content
    assert r"{\fscx108\fscy108\t(0,90,\fscx100\fscy100)}" in content
    assert r"{\c&H006DB8E8&}SEVEN" in content
    assert r"{\c&H004848FF&}MASSIVE" in content


def test_director_plan_schema_and_sanitization():
    schema = resolve.director_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) >= {"scenes", "beats", "audio_cues", "watermark_strategy"}

    plan = resolve.DirectorPlan(
        watermark_strategy="Apply delogo=x=574:y=1134:w=52:h=52 on every 720x1280 Omni source before scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920. Preserve full-bleed framing and verify removal in BR_ZOOM.",
        target_duration_sec=39.2,
        hook_note="x" * 500,
        scenes=[
            resolve.DirectorScenePlan(
                idx=2, trim_windows=[[1.5, 4.0], [3.0, 2.0]], speed=1.2,
                transition="bogus_fade", movement="punch", shake_at=0.8,
                defect_note="floating double door " * 25,
            )
        ],
        beats=[resolve.DirectorBeat(at_sec=0.0, kind="hook_zoom", note="open")],
        audio_cues=[resolve.DirectorAudioCue(name="sub_drop", kind="spot", start_sec=3.2, gain_db=-7)],
    )
    clean = resolve.sanitize_director_plan(plan)
    assert clean.scenes[0].trim_windows == [[1.5, 4.0]]
    assert clean.scenes[0].transition == "fade"


def test_primary_edit_attaches_image_flags_and_web_search(tmp_path, monkeypatch):
    ctx = FakeCtx(tmp_path)
    guide = tmp_path / "skills/viral-editing-playbook/SKILL.md"
    guide.parent.mkdir(parents=True)
    guide.write_text("# Brief\n", encoding="utf-8")
    qc = tmp_path / "exports/qc/qc_s001.jpg"
    qc.parent.mkdir(parents=True)
    qc.write_bytes(b"\xff\xd8\xff\xd9")
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio/words.srt").write_text("1\n00:00:00,000 --> 00:00:00,500\nHi\n", encoding="utf-8")
    clip = tmp_path / "clips/s001.mp4"
    clip.parent.mkdir()
    clip.write_bytes(b"mp4")
    work = tmp_path / "exports/kdenlive-test"
    (work / "project/artifacts").mkdir(parents=True)
    for name in ("delivery.mp4", "editable.kdenlive", "editable.otio"):
        (work / "project/artifacts" / name).write_bytes(b"ok")
    master = work / "narration-mix.wav"
    master.write_bytes(b"wav")
    (work / "project/project.json").write_text(json.dumps({
        "settings": {"width": 1080, "height": 1920, "fps": {"numerator": 24, "denominator": 1}},
        "assets": [{"id": "a1", "location": {"kind": "external", "path": str(master)}}],
        "tracks": [{"kind": "audio", "muted": False, "clips": [
            {"assetId": "a1", "timelineStart": 0, "sourceIn": 0, "sourceOut": 24,
             "audio": {"muted": False, "volume": 1}},
        ]}],
        "captions": [{"start": 0, "text": "Hi"}],
    }), encoding="utf-8")
    monkeypatch.setattr(resolve, "tools", lambda *a: ("codex.exe", []))
    monkeypatch.setattr(resolve, "composite", lambda *a: {})
    ep = SimpleNamespace(
        episode_id="ep-t", story_lane="original_format", captions_srt="audio/words.srt",
        scenes=[SimpleNamespace(idx=1, phase="Hook", motion_prompt="", voice_line="Hi", duration_sec=1.0, clip_path="clips/s001.mp4")],
    )
    seg = SimpleNamespace(path=clip, frames=24, transition=None, scene_idx=1)
    resolve.primary_edit(ctx, ep, [clip], work, prepared=([seg], master, []), qc_sheets={"s001": qc.as_posix()})
    codex_calls = [c for c in ctx.commands if c[0] == "codex.exe"]
    assert codex_calls
    cmd = codex_calls[0]
    assert "-i" in cmd and str(qc) in cmd
    assert "--web-search" in cmd and resolve.CODEX_WEB_SEARCH_MODE in cmd


def test_trim_narration_removes_dead_air_tail(tmp_path):
    ctx = FakeCtx(tmp_path)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    wav = audio_dir / "s001.wav"
    # 1.2s of 440Hz tone followed by 3.0s of silence = 4.2s total.
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1.2",
        "-af", "volume=0.5,apad=pad_dur=3.0",
        "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(wav),
    ], check=True)
    (audio_dir / "timings.json").write_text(json.dumps({
        "words": [
            {"word": "Hello", "start": 0.0, "end": 0.5, "probability": 0.99},
            {"word": "world.", "start": 0.5, "end": 1.1, "probability": 0.99},
            {"word": "world.", "start": 1.1, "end": 1.15, "probability": 0.01},
        ]
    }), encoding="utf-8")
    ep = SimpleNamespace(scenes=[
        SimpleNamespace(idx=1, audio_path="audio/s001.wav", duration_sec=4.2),
    ])
    work = tmp_path / "work"
    work.mkdir()
    plan = trim_narration_and_map(ctx, ep, work, final_tail_sec=0.30)
    assert plan.total_duration == pytest.approx(1.5, abs=0.18)
    assert plan.trimmed_dead_air_sec > 2.4
    assert [w["word"] for w in plan.words] == ["Hello", "world."]


def test_verify_final_qc_flags_dead_air_and_passes_dynamic_clip(tmp_path):
    ctx = FakeCtx(tmp_path)
    # 16s clip with 3s silence gap in the middle -> must fail dead_air_gt_1_5s.
    bad = tmp_path / "bad.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=0x2a4060:s=1080x1920:r=24:d=16",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=16",
        "-af", "volume='if(between(t,5,8),0,0.2)':eval=frame",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(bad),
    ], check=True)
    ok, report = resolve.verify_final_qc(ctx, tmp_path, bad)
    assert not ok
    assert any(i.startswith("dead_air_gt_1_5s") for i in report["issues"])
    assert (tmp_path / "exports/qc/final_qc.jpg").is_file()
