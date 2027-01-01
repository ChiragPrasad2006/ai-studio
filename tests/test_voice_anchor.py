import json
import math
import re
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from pipeline import gpu_mutex
from pipeline.stages import media_audio, stage_audio_video
from scripts import create_voice_anchor
from workers import qwen3_tts_runner, tts_worker, voice_audio

RATE = 24_000


def test_year_pronunciation_and_caption_timing(tmp_path, monkeypatch):
    assert voice_audio.pronounce_years("In 1872. 1905, 2000, 2003 and 2026.") == (
        "In eighteen seventy-two. nineteen oh five, two thousand, "
        "two thousand three and twenty twenty-six."
    )
    assert voice_audio.pronounce_years("Prices: $1,872.50; item A1872.") == (
        "Prices: $1,872.50; item A1872."
    )
    words = [
        SimpleNamespace(word=word, start=i * 0.2, end=(i + 1) * 0.2, probability=0.9)
        for i, word in enumerate(("In", "eighteen", "seventy", "two.", "Now"))
    ]
    segment = SimpleNamespace(words=words)
    whisper = Mock()
    whisper.transcribe.return_value = ([segment], SimpleNamespace(language="en", duration=1))
    monkeypatch.setattr(tts_worker, "WhisperModel", Mock(return_value=whisper))

    wav, srt, timing = (tmp_path / name for name in ("narration.wav", "captions.srt", "timings.json"))
    result = tts_worker._run_faster_whisper_word_timings(
        wav, srt, timing, initial_prompt="In 1872. Now"
    )
    whisper.transcribe.assert_called_once_with(
        str(wav), word_timestamps=True, initial_prompt="In 1872. Now"
    )
    assert [word["word"] for word in result["words"]] == ["In", "1872.", "Now"]
    assert result["words"][1]["start"] == 0.2
    assert result["words"][1]["end"] == 0.8
    assert "In 1872." in srt.read_text(encoding="utf-8")


def test_anchor_install_and_validation(tmp_path, monkeypatch):
    wav = tmp_path / "alder_wick_voice.wav"
    text = wav.with_suffix(".txt")
    monkeypatch.setattr(create_voice_anchor, "ANCHOR_WAV", wav)
    monkeypatch.setattr(create_voice_anchor, "ANCHOR_TXT", text)
    monkeypatch.setattr(voice_audio, "ANCHOR_WAV", wav)
    monkeypatch.setattr(voice_audio, "ANCHOR_TXT", text)
    assert voice_audio.voice_reference("clone") == (
        voice_audio.CUSTOM_MODEL, None, None, voice_audio.MISSING_ANCHOR_WARNING
    )
    supplied = tmp_path / "provided.wav"
    transcript = tmp_path / "provided.txt"
    transcript.write_text("The rain remained.", encoding="utf-8")
    bad_pcm = b"\x00\x01" * 7 * RATE
    media_audio.write_wav(supplied, RATE, bad_pcm)
    with pytest.raises(ValueError, match="8–12 seconds"):
        create_voice_anchor.lock_reference(supplied, transcript)
    assert not wav.exists() and not text.exists()

    media_audio.write_wav(supplied, RATE, b"\x00\x01" * 9 * RATE)
    assert create_voice_anchor.lock_reference(supplied, transcript) == 9
    assert create_voice_anchor.lock_reference() == 9
    assert wav.read_bytes() == supplied.read_bytes()
    assert voice_audio.voice_reference("clone") == (
        voice_audio.BASE_MODEL, str(wav), "The rain remained.", None
    )
    with pytest.raises(FileExistsError, match="already locked"):
        create_voice_anchor.lock_reference(supplied, transcript)
    text.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="exact spoken transcript"):
        voice_audio.voice_reference("clone")


def test_clone_prompt_is_created_once_and_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen3_tts_runner, "CACHE_ROOT", tmp_path)
    model = Mock()
    model.generate_voice_clone.return_value = ([[0.0]], RATE)
    load = Mock(return_value=model)
    fake_torch = SimpleNamespace(cuda=Mock(), bfloat16=object())
    fake_torch.cuda.max_memory_allocated.return_value = 2048
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", SimpleNamespace(
        Qwen3TTSModel=SimpleNamespace(from_pretrained=load)
    ))
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(write=Mock()))
    anchor = tmp_path / "reference.wav"
    anchor.write_bytes(b"ref")
    result = qwen3_tts_runner.synthesize({
        "beats": [
            {"text": "In 1872.", "instruct": "tone: whisper"},
            {"text": "It happened again.", "instruct": "tone: shout"},
        ],
        "beats_dir": str(tmp_path),
        "ref_audio_path": str(anchor),
        "ref_text": "The rain remained.",
    })
    assert load.call_args.args[0] == voice_audio.BASE_MODEL
    assert result["mode"] == "clone"
    model.create_voice_clone_prompt.assert_called_once_with(
        ref_audio=str(anchor), ref_text="The rain remained."
    )
    assert [call.kwargs for call in model.generate_voice_clone.call_args_list] == [
        {
            "text": "In eighteen seventy-two.",
            "language": "English",
            "voice_clone_prompt": model.create_voice_clone_prompt.return_value,
            "temperature": 0.6,
        },
        {
            "text": "It happened again.",
            "language": "English",
            "voice_clone_prompt": model.create_voice_clone_prompt.return_value,
            "temperature": 0.6,
        },
    ]
    model.generate_custom_voice.assert_not_called()


def _waveform(path, seconds):
    frames = round(RATE * seconds)
    amplitude = 0.11 * 32767
    pcm = bytearray(2 * frames)
    for i in range(RATE // 5, frames - RATE // 5):
        struct.pack_into("<h", pcm, 2 * i, int(amplitude * math.sin(2 * math.pi * 440 * i / RATE)))
    media_audio.write_wav(path, RATE, pcm)


def test_scene_loudness_trimming_and_exact_final_tail(tmp_path):
    raw = tmp_path / "raw.wav"
    ordinary = tmp_path / "ordinary.wav"
    final = tmp_path / "final.wav"
    _waveform(raw, 3.0)
    voice_audio.trim_speech(raw, RATE)
    voice_audio.polish_scene(raw, ordinary)
    voice_audio.polish_scene(raw, final, final=True)
    with wave.open(str(ordinary), "rb") as stream:
        frames = stream.getnframes()
        assert any(stream.readframes(frames))
    assert 2.60 < frames / RATE < 2.80
    with wave.open(str(final), "rb") as stream:
        assert stream.getnframes() == frames + RATE // 2
        assert any(stream.readframes(frames))
        assert stream.readframes(RATE // 2) == bytes(RATE)

    report = voice_audio._ffmpeg(
        final, voice_audio.LOUDNORM + ":print_format=json", RATE, loglevel="info"
    )
    levels = json.loads(re.search(r'\{\s*"input_i".*?\}', report, re.S)[0])
    assert float(levels["input_i"]) == pytest.approx(-16, abs=0.3)
    assert float(levels["input_tp"]) <= -1.4


@pytest.mark.parametrize("seconds", [2, 10.2])
def test_omni_slot_preserves_exact_final_duration(tmp_path, seconds):
    raw = tmp_path / "raw.wav"
    final = tmp_path / "final.wav"
    _waveform(raw, seconds)
    voice_audio.polish_scene(raw, final, final=True, slot_seconds=10)
    with wave.open(str(final), "rb") as stream:
        assert stream.getnframes() == 10 * RATE
        stream.setpos(round(9.5 * RATE))
        assert stream.readframes(RATE // 2) == bytes(RATE)


def test_omni_audio_stage_requests_ten_second_slots(tmp_path):
    scenes = [SimpleNamespace(idx=i, voice_line="Line") for i in range(1, 7)]
    episode = SimpleNamespace(story_lane="original_format", scenes=scenes)

    def run(argv, **kwargs):
        if argv[0] == "ffprobe":
            assert Path(argv[-1]).is_file()
            return json.dumps({"streams": [
                {"codec_type": "audio", "codec_name": "pcm_s16le",
                 "duration": "60" if Path(argv[-1]).name == "narration.wav" else "10"}
            ]})
        work = Path(argv[-1])
        assert json.loads((work / "layout.json").read_text()) == {"scene_slot": 10}
        names = [f"s{scene.idx:03d}.wav" for scene in episode.scenes]
        for name in (*names, "narration.wav", "timings.json", "words.srt"):
            (work / name).write_text("data", encoding="utf-8")
        return ""

    ctx = SimpleNamespace(folder=tmp_path, root=tmp_path, gpu=Mock(), check=Mock(), run=run)
    stage_audio_video.audio(ctx, episode)
    assert [scene.duration_sec for scene in episode.scenes] == [10] * 6


def test_standalone_gpu_uses_shared_lease_and_seven_gib(monkeypatch):
    from pipeline import runtime

    lock = Mock(return_value=MagicMock())
    monkeypatch.setattr(runtime, "win_job", lambda: SimpleNamespace(gpu_lease=lock))
    monkeypatch.setattr(gpu_mutex, "engines", lambda **_: iter(()))
    monkeypatch.setattr(gpu_mutex, "free_mb", lambda: 7 * 1024 - 1)
    with pytest.raises(RuntimeError, match="7168 MiB"):
        with gpu_mutex.standalone_gpu():
            pytest.fail("GPU work started without 7 GiB free")
    monkeypatch.setattr(gpu_mutex, "free_mb", lambda: 7 * 1024)
    with gpu_mutex.standalone_gpu():
        lock.return_value.__enter__.assert_called()
    assert lock.call_count == 2


def test_venv_launcher_does_not_mask_another_engine(monkeypatch):
    argv = [sys.executable, "workers/tts_worker.py"]
    monkeypatch.setattr(sys, "orig_argv", argv)
    processes = [SimpleNamespace(pid=pid, info={"name": "python.exe", "cmdline": argv})
                 for pid in (gpu_mutex.os.getppid(), gpu_mutex.os.getpid(), -1)]
    monkeypatch.setattr(gpu_mutex.psutil, "process_iter", lambda _: processes)
    assert list(gpu_mutex.engines(exclude_pid=gpu_mutex.os.getpid())) == ["python.exe"]
