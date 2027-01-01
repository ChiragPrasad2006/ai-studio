import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from pipeline.stages import media_audio, stage_audio_video as media


def test_markers():
    parts = media_audio.parts("[whisper] First [gasp] [pause:0.25s] next [silence]")
    assert parts == [
        ("speech", "First", "whisper"),
        ("gasp", 0.36, ""),
        ("pause", 0.25, ""),
        ("speech", "next", "whisper"),
        ("pause", 0.8, ""),
    ]
    assert media_audio.event("pause", 0.25, 24000) == bytes(12000)
    assert any(media_audio.event("gasp", 0.36, 24000))
    with pytest.raises(ValueError):
        media_audio.parts("[pause:99] ")


def test_narration_clips_and_word_timing(tmp_path, monkeypatch):
    from workers import tts_worker as tts

    def speech(beats, folder, *_):
        result = []
        for beat in beats:
            path = folder / f"{beat['shot_index']}.wav"
            media_audio.write_wav(path, 24000, b"\x01\x00" * 24000)
            result.append({"wav_path": str(path)})
        return {"beats": result}

    captured_prompts = []

    def fake_whisper(*args, **kwargs):
        captured_prompts.append(kwargs.get("initial_prompt"))
        return {
            "words": [
                {"word": "Hello", "start": 0, "end": 0.9},
                {"word": "there", "start": 1.6, "end": 2.6},
            ]
        }

    def polish(source, destination, *, final, slot_seconds):
        with media_audio.wave.open(str(source), "rb") as stream:
            rate = stream.getframerate()
            pcm = stream.readframes(stream.getnframes())
        media_audio.write_wav(destination, rate, pcm + bytes(rate if final else 0))

    monkeypatch.setattr(media_audio, "trim_speech", lambda *_: None)
    monkeypatch.setattr(media_audio, "polish_scene", polish)
    monkeypatch.setattr(tts, "_synthesize_qwen3", speech)
    monkeypatch.setattr(tts, "_run_faster_whisper_word_timings", fake_whisper)
    lines = {1: "[tone: dry, brisk pace] Hello [pause]", 2: "[gasp] there"}
    media_audio.generate(tmp_path, lines)
    media_audio.captions(tmp_path, lines)
    assert captured_prompts == ["Hello there"]
    assert (tmp_path / "narration.wav").stat().st_size == 44 + 48000 * 3.26
    assert (tmp_path / "words.srt").read_text().splitlines() == [
        "1",
        "00:00:00,000 --> 00:00:00,900",
        "Hello",
        "",
        "2",
        "00:00:01,600 --> 00:00:02,600",
        "there",
    ]


def test_audio_gate_and_probe(tmp_path):
    ctx = SimpleNamespace(folder=tmp_path, root=tmp_path, gpu=Mock(), check=Mock())
    ep = SimpleNamespace(
        story_lane="verified_case", scenes=[SimpleNamespace(idx=1, voice_line="Test")]
    )
    ctx.gpu.wait_free.side_effect = RuntimeError("occupied")
    ctx.run = Mock()
    with pytest.raises(RuntimeError, match="occupied"):
        media.audio(ctx, ep)
    ctx.run.assert_not_called()
    ctx.gpu.wait_free.side_effect = None

    def run(argv, **kwargs):
        if "pipeline.stages.media_audio" in argv:
            work = Path(argv[-1])
            for name in ("s001.wav", "narration.wav", "timings.json", "words.srt"):
                (work / name).write_text("data")
            return ""
        assert argv[0] == "ffprobe"
        return json.dumps(
            {
                "streams": [
                    {
                        "codec_type": "audio",
                        "codec_name": "pcm_s16le",
                        "duration": "2.1375",
                    }
                ]
            }
        )

    ctx.run.side_effect = run
    media.audio(ctx, ep)
    assert ctx.gpu.wait_free.call_count == 3
    assert ep.scenes[0].duration_sec == 2.1375
    assert ep.captions_srt == "audio/words.srt"


def test_whisper_prompt_strips_stage_tags(tmp_path):
    prompt = media.build_whisper_prompt(
        [
            "[tone: dry, brisk pace] In Alderwick, [pause] Leo forgot.",
            "[gasp] Constable Clara Bell stepped in.",
        ]
    )
    assert prompt == "In Alderwick, Leo forgot. Constable Clara Bell stepped in."
    assert "[" not in prompt and "]" not in prompt
    written = []
    ctx = SimpleNamespace(folder=tmp_path, root=tmp_path, gpu=Mock(), check=Mock())
    ep = SimpleNamespace(
        story_lane="verified_case",
        scenes=[
            SimpleNamespace(
                idx=1, voice_line="[tone: dry] In 1872, Leo forgot the calendar. [pause]"
            )
        ],
    )

    def run(argv, **kwargs):
        if "pipeline.stages.media_audio" in argv:
            work = Path(argv[-1])
            written.append((work / "whisper_prompt.txt").read_text(encoding="utf-8"))
            for name in ("s001.wav", "narration.wav", "timings.json", "words.srt"):
                (work / name).write_text("data", encoding="utf-8")
            return ""
        return json.dumps(
            {"streams": [{"codec_type": "audio", "codec_name": "pcm_s16le", "duration": "2.0"}]}
        )

    ctx.run = Mock(side_effect=run)
    media.audio(ctx, ep)
    assert written == ["In 1872, Leo forgot the calendar."]


@pytest.mark.parametrize("duration", [0.45, 1.025, 4.774, 8.1])
def test_wan_duration(duration):
    template = json.loads(Path("workflows/wan22_i2v_api.json").read_text())
    scene = SimpleNamespace(idx=2, motion_prompt="Pan", duration_sec=duration)
    workflow = media.workflow_for(template, scene, "s002.png")
    frames = workflow["7"]["inputs"]["length"]
    assert frames % 4 == 1
    assert frames / workflow["10"]["inputs"]["fps"] == pytest.approx(
        duration, abs=0.001
    )
    assert workflow["12"]["inputs"]["image"] == "s002.png"
    assert workflow["5"]["inputs"]["text"] == "Pan"


def test_video_probe_rejects_nonvideo(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"bad")
    ctx = SimpleNamespace(run=Mock(return_value='{"streams": []}'))
    with pytest.raises(ValueError, match="Missing video stream"):
        media.probe(ctx, path, "video")


def test_resume_validates_clip_and_motion(tmp_path, monkeypatch):
    ctx = SimpleNamespace(
        folder=tmp_path, root=Path.cwd(), gpu=Mock(), check=Mock(), process=MagicMock()
    )
    scene = SimpleNamespace(
        idx=1,
        motion_prompt="Pan",
        duration_sec=2.4,
        audio_path="audio/s001.wav",
        keyframe_path="assets/keyframe_001.png",
    )
    ep = SimpleNamespace(scenes=[scene])
    for name in (scene.keyframe_path, scene.audio_path):
        path = tmp_path / name
        path.parent.mkdir()
        if name.endswith(".png"):
            from PIL import Image

            Image.new("RGB", (64, 64), "navy").save(path, format="PNG")
        else:
            path.write_bytes(b"fixture")
    monkeypatch.setattr(media, "probe", lambda *args: 2.4)
    monkeypatch.setattr(media, "wait_for_server", Mock())

    def render(*args):
        next((tmp_path / "clips").glob("*/output")).joinpath(
            "s001_00001_.mp4"
        ).write_bytes(b"clip")

    monkeypatch.setattr(media, "render", render)
    media.video(ctx, ep)
    assert scene.clip_path == "clips/s001.mp4"
    media.video(ctx, ep)
    assert ctx.process.call_count == 1
    scene.motion_prompt = "Zoom"
    media.video(ctx, ep)
    assert ctx.process.call_count == 2
    (tmp_path / scene.clip_path).write_bytes(b"corrupt")
    media.video(ctx, ep)
    assert ctx.process.call_count == 3
