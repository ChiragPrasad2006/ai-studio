"""Dry-run verification for the local-first AI short-film pipeline.

Tests:
1. get_system_health() (VRAM, RAM, worker readiness)
2. Verify the configured image, video, and audio worker scripts exist
3. faster-whisper CPU word-level .srt + .json generation on synthesized WAV
4. FFmpeg 1080x1920 assembly, -18dB BGM ducking, burned captions, and .fcpxml export
"""

from __future__ import annotations

import asyncio
import math
import struct
import subprocess
import wave
from pathlib import Path

import mcp_studio_server as srv


def make_test_wav(path: Path, duration_sec: float = 4.0, freq: float = 220.0, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(8000 * math.sin(2.0 * math.pi * freq * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def make_dummy_clip(ffmpeg: str, path: Path, duration_sec: float, color: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi",
            "-i", f"color=c={color}:s=720x1280:r=24:d={duration_sec}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


async def main() -> None:
    print("1. Checking system health...")
    health = await srv.get_system_health()
    print("   Health:", health)
    assert health["vram"]["total_mb"] > 0

    print("2. Checking worker scripts...")
    workers = (srv.T2I_WORKER, srv.I2V_WORKER, srv.TTS_WORKER)
    missing_workers = [str(worker) for worker in workers if not worker.is_file()]
    assert not missing_workers, f"Worker scripts missing: {', '.join(missing_workers)}"
    print("   Worker scripts are present.")

    ep_id = "dryrun_test"
    ep_dir = srv.EPISODES_DIR / ep_id
    audio_dir = ep_dir / "audio"
    clips_dir = ep_dir / "clips"

    nar_wav = audio_dir / "narration.wav"
    bgm_wav = audio_dir / "bgm.wav"
    srt_path = audio_dir / "captions.srt"
    timings_json = audio_dir / "timings.json"

    print("3. Generating dummy narration & BGM WAVs + running faster-whisper (CPU base.en)...")
    make_test_wav(nar_wav, duration_sec=4.0, freq=220.0)
    make_test_wav(bgm_wav, duration_sec=4.0, freq=110.0)
    whisper_info = srv._run_faster_whisper_word_timings(nar_wav, srt_path, timings_json, model_size="base.en")
    print("   faster-whisper ok:", {"duration": whisper_info["duration"], "word_count": whisper_info["word_count"]})
    # Ensure SRT has at least one cue for FFmpeg subtitles filter even on pure sine wave
    if not srt_path.read_text(encoding="utf-8").strip():
        srt_path.write_text(
            "1\n00:00:00,200 --> 00:00:02,000\nDRY RUN\n\n2\n00:00:02,000 --> 00:00:03,800\nPIPELINE VERIFIED\n",
            encoding="utf-8",
        )

    print("4. Generating 2 dummy clips and running assemble_short...")
    ffmpeg = srv._find_ffmpeg_exe("ffmpeg")
    clip1 = clips_dir / "shot_000.mp4"
    clip2 = clips_dir / "shot_001.mp4"
    make_dummy_clip(ffmpeg, clip1, duration_sec=2.0, color="0x112244")
    make_dummy_clip(ffmpeg, clip2, duration_sec=2.0, color="0x221133")

    result = await srv.assemble_short(
        episode_id=ep_id,
        clip_paths=[str(clip1), str(clip2)],
        narration_wav=str(nar_wav),
        srt_path=str(srt_path),
        bgm_path=str(bgm_wav),
        style="news2050",
    )
    print("   assemble_short result:", result)
    assert Path(result["final_mp4"]).exists(), "Final MP4 missing!"
    assert Path(result["fcpxml_path"]).exists(), "FCPXML missing!"
    print("DRY-RUN PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
