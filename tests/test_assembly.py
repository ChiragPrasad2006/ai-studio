import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from pipeline.assembly import assemble_documentary, ensure_rain, rain_cue
from pipeline.stages import stage_codex_resolve as editor


class OfflineMedia:
    def __init__(self, root):
        self.root = self.folder = root
        self.commands = []

    def check(self):
        pass

    def run(self, argv, *, cwd=None, timeout=60):
        assert argv[0] in {"ffmpeg", "ffprobe"}
        self.commands.append([str(value) for value in argv])
        return subprocess.run(
            argv, cwd=cwd, timeout=timeout, check=True, capture_output=True, text=True,
        ).stdout


def create_clip(ctx, path, color, seconds, fps=24):
    path.parent.mkdir(parents=True, exist_ok=True)
    ctx.run([
        "ffmpeg", "-v", "error", "-n", "-f", "lavfi", "-i",
        f"color={color}:s=144x256:r={fps}:d={seconds}", "-c:v", "libx264",
        "-threads", "2", "-pix_fmt", "yuv420p", path,
    ])


def create_tone(ctx, path, tone, seconds):
    path.parent.mkdir(parents=True, exist_ok=True)
    ctx.run([
        "ffmpeg", "-v", "error", "-n", "-f", "lavfi", "-i",
        f"sine=frequency={tone}:sample_rate=48000:duration={seconds}",
        "-af", "volume=3", path,
    ])


def frame_at(path, time):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", str(time), "-i", path,
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    return np.frombuffer(raw, dtype=np.uint8).reshape(1920, 1080, 3)


def loudness_of(ctx, path):
    ctx.run([
        "ffmpeg", "-v", "error", "-i", path, "-af",
        "loudnorm=I=-16:print_format=json:stats_file=check-loudness.json", "-f", "null", "-",
    ], cwd=ctx.root)
    return float(json.loads((ctx.root / "check-loudness.json").read_text())["input_i"])


def read_samples(path):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "1", "-ar", "48000", "-",
    ])
    return np.frombuffer(raw, dtype="<f4")


def tone_amplitude(audio, frequency, start, stop):
    window = audio[round(start * 48000):round(stop * 48000)]
    omega = 2 * np.pi * frequency / 48000
    return abs(np.dot(window, np.exp(-1j * omega * np.arange(len(window))))) / len(window)


def test_generic_beats_still_vary_by_lane():
    from pipeline.assembly import short_beats

    scenes = [SimpleNamespace(phase="Scene", duration_sec=3)] * 4
    for lane, style in [("verified_case", "fadeblack"), ("original_format", "smoothleft")]:
        beats = list(short_beats(scenes, [], lane))
        assert [beat.transition for beat in beats[1:]] == ["fade", style, "fade"]


def test_procedural_rain_is_reused_and_loopable(tmp_path):
    path = ensure_rain(tmp_path)
    original = path.stat().st_mtime_ns
    assert path == ensure_rain(tmp_path)
    assert path.stat().st_mtime_ns == original
    with wave.open(str(path), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getnframes()) == (24000, 1, 1440000)
        head = np.frombuffer(audio.readframes(2400), dtype="<i2").astype(float)
        audio.setpos(audio.getnframes() - 2400)
        tail = np.frombuffer(audio.readframes(2400), dtype="<i2").astype(float)
    assert 500 < np.std(head) < 6000
    assert abs(head[0] - tail[-1]) < 3 * np.std(np.diff(tail))


def test_short_uses_pacing_specific_transitions_and_timed_ducked_spots(tmp_path):
    ctx = OfflineMedia(tmp_path)
    shots = [
        ("Static tableau", "red"), ("Montage", "green"), ("Time jump", "blue"),
        ("Evidence reveal", "orange"), ("Twist", "white"), ("Closing", "purple"),
    ]
    scenes = [SimpleNamespace(phase=phase, duration_sec=1.0) for phase, _ in shots]
    clips = [tmp_path / "clips" / f"{i}.mp4" for i in range(len(shots))]
    for clip, (_, color) in zip(clips, shots, strict=True):
        create_clip(ctx, clip, color, 1)
    voice = ctx.folder / "audio/narration.wav"
    duration = float(len(shots))
    create_tone(ctx, voice, 410, duration)
    spot = ctx.folder / "assets/spot.wav"
    create_tone(ctx, spot, 1370, 0.3)
    (voice.parent / "words.srt").write_text(
        "1\n00:00:01,060 --> 00:00:01,600\nCaption timing\n", encoding="utf-8",
    )
    work = tmp_path / "edit"
    work.mkdir()
    cues = [
        rain_cue(ctx.root),
        {"path": str(spot), "kind": "spot", "name": "twist", "start": 4.25, "gain_db": -16},
    ]
    ep = SimpleNamespace(scenes=scenes, story_lane="verified_case")
    prepared = editor.prepare_short(ctx, ep, clips, work, cues=cues)
    target = work / "final.mp4"
    editor.assemble_fallback(ctx, ep, clips, work, target, prepared=prepared)

    assert editor.probe_export(ctx, target, min_duration=0.1) == pytest.approx(duration, abs=0.05)
    picture, _, staged_cues = prepared
    assert [s.transition for s in picture if s.transition] == [
        "fadeblack", "fadeblack", "smoothleft", "slideleft", "fade",
    ]
    assert all(s.frames == 6 for s in picture if s.transition)
    assert sum(segment.frames for segment in picture) == 24 * duration
    assert all(Path(cue["path"]).parent == work for cue in staged_cues)
    filters = "\n".join(command[index + 1] for command in ctx.commands
                        for index, item in enumerate(command[:-1])
                        if item in {"-filter_complex", "-vf"})
    for style in ("fade", "fadeblack", "smoothleft", "slideleft"):
        assert f"xfade=transition={style}:duration=0.25" in filters
    assert "xfade=transition=dissolve" not in filters
    for effect in (
        "vignette=", "noise=", "1+0.04", "1+0.06", "colorbalance=", "sidechaincompress=",
        "ns=3840", "volume=-24dB", "volume=-16dB", "adelay=204000S", "afade=t=out:st=5.500",
    ):
        assert effect in filters
    midpoint = frame_at(target, 1.99)[960, 540].mean()
    blue = frame_at(target, 2.3)[960, 540]
    assert int(blue[2]) - int(blue[0]) > 100
    assert midpoint < 0.40 * blue.mean()
    assert frame_at(target, 5.95).max() < 15
    mixed = read_samples(target)
    effect_gain = tone_amplitude(mixed, 1370, 4.33, 4.46)
    assert effect_gain > 8 * tone_amplitude(mixed, 1370, 3.65, 3.78)
    assert tone_amplitude(mixed, 410, 1.4, 1.55) > 5 * tone_amplitude(mixed, 410, 5.94, 5.99)
    assert loudness_of(ctx, target) == pytest.approx(-16, abs=0.6)


def test_documentary_has_dividers_unshifted_voices_and_one_continuous_bed(tmp_path):
    ctx = OfflineMedia(tmp_path)
    parts = []
    for i, (color, tone) in enumerate((("red", 430), ("blue", 730)), 1):
        episode = tmp_path / f"ep{i}"
        path = episode / "exports" / "part.mp4"
        create_clip(ctx, path, color, 2)
        create_tone(ctx, episode / "audio/narration.wav", tone, 2)
        parts.append((path, 2))
    target = tmp_path / "documentary.mp4"
    assert assemble_documentary(ctx, parts, target) == pytest.approx(4.0, abs=0.04)
    graph = "\n".join(command[index + 1] for command in ctx.commands
                      for index, flag in enumerate(command[:-1])
                      if flag in {"-vf", "-filter_complex"})
    assert "xfade=transition=fade:duration=0.4" in graph
    assert "drawtext=text='PART 02'" in graph
    assert graph.count("volume=-24dB") == 1
    probe = json.loads(ctx.run([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", target,
    ]))
    video = next(item for item in probe["streams"] if item["codec_type"] == "video")
    assert (int(video["nb_frames"]), video["r_frame_rate"]) == (120, "30/1")
    center = frame_at(target, 2)[960, 540]
    assert center[0] > 50 and center[2] > 50
    divider_region = frame_at(target, 2.5)[120:180, 60:250]
    assert (divider_region[:, :, 0] > 200).sum() > 30
    audio = read_samples(target)
    assert tone_amplitude(audio, 430, 1.8, 1.9) > 10 * tone_amplitude(audio, 730, 1.8, 1.9)
    assert tone_amplitude(audio, 730, 2.1, 2.2) > 10 * tone_amplitude(audio, 430, 2.1, 2.2)
    assert loudness_of(ctx, target) == pytest.approx(-16, abs=0.6)
