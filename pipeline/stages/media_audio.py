"""Isolated narration worker. The caller owns the GPU lease and Windows Job Object."""

import json
import re
import sys
import wave
from pathlib import Path


CUE = re.compile(r"\[([^\[\]\r\n]+)\]")
PAUSE = re.compile(r"(pause|silence|beat)(?:\s*[: ]\s*(\d+(?:\.\d+)?)\s*s?)?", re.I)


def parts(line):
    """Separate audible events from delivery instructions before passing text to TTS."""
    delivery = []
    result = []
    for i, part in enumerate(CUE.split(line)):
        part = part.strip()
        if not part:
            continue
        if i % 2 == 0:
            result.append(("speech", part, ", ".join(delivery)))
            continue
        pause = PAUSE.fullmatch(part)
        if pause:
            default = 0.8 if pause[1].lower() == "silence" else 0.4
            seconds = float(pause[2] or default)
            if not 0 < seconds <= 5:
                raise ValueError("Pause must be between zero and five seconds")
            result.append(("pause", seconds, ""))
        elif part.casefold() in {"gasp", "gasps"}:
            result.append(("gasp", 0.36, ""))
        else:
            delivery.append(part)
    if not any(kind == "speech" for kind, _, _ in result):
        raise ValueError("Voice line requires spoken text")
    return result


def event(kind, seconds, rate):
    count = round(rate * seconds)
    if kind == "pause":
        return bytes(2 * count)
    # A short filtered inhalation with a fast attack and a taper, including on Kokoro.
    import numpy as np

    noise = np.random.default_rng(42).standard_normal(count)
    frequencies = np.fft.rfftfreq(count, 1 / rate)
    spectrum = np.fft.rfft(noise)
    spectrum[(frequencies < 550) | (frequencies > 3400)] = 0
    filtered = np.fft.irfft(spectrum, n=count)
    t = np.arange(count) / count
    samples = filtered * t * (1 - t) ** 3
    return (samples * (8500 / np.max(abs(samples)))).astype("<i2").tobytes()


def write_wav(path, rate, pcm):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)


def generate(folder, lines):
    from workers import tts_worker as tts

    batches = {idx: parts(line) for idx, line in lines.items()}
    beats = []
    for batch in batches.values():
        for kind, value, instruct in batch:
            if kind == "speech":
                beats.append(
                    {"shot_index": len(beats), "text": value, "instruct": instruct}
                )
    beats_dir = folder / "beats"
    beats_dir.mkdir(exist_ok=True)
    try:
        output = tts._synthesize_qwen3(
            beats, beats_dir, folder, "custom", "Ryan", None, None
        )
        items = output["beats"]
        backend = "qwen3"
    except (RuntimeError, FileNotFoundError):
        items = tts._synthesize_kokoro(beats, beats_dir)
        backend = "kokoro"
    if len(items) != len(beats):
        raise ValueError("Incomplete TTS batch")
    spoken = iter(items)
    rate = None
    for idx, batch in batches.items():
        audio = []
        for kind, value, _ in batch:
            if kind != "speech":
                audio.append((kind, value))
                continue
            with wave.open(next(spoken)["wav_path"], "rb") as source:
                rate = rate or source.getframerate()
                if (
                    source.getnchannels(),
                    source.getsampwidth(),
                    source.getframerate(),
                ) != (1, 2, rate):
                    raise ValueError("Expected uniform mono PCM16 speech")
                audio.append((kind, source.readframes(source.getnframes())))
        pcm = b"".join(
            value if kind == "speech" else event(kind, value, rate)
            for kind, value in audio
        )
        if not pcm:
            raise ValueError("Empty speech waveform")
        write_wav(folder / f"s{idx:03d}.wav", rate, pcm)
    print(backend)


def captions(folder, indices, initial_prompt=None):
    from workers import tts_worker as tts

    if initial_prompt is None:
        prompt_file = folder / "whisper_prompt.txt"
        if prompt_file.is_file():
            initial_prompt = prompt_file.read_text(encoding="utf-8").strip() or None
        elif isinstance(indices, dict):
            cleaned = [
                " ".join(CUE.sub(" ", str(text)).split())
                for text in indices.values()
            ]
            initial_prompt = " ".join(part for part in cleaned if part) or None
    audio = bytearray()
    rate = None
    for idx in indices:
        with wave.open(str(folder / f"s{idx:03d}.wav"), "rb") as source:
            rate = rate or source.getframerate()
            if source.getframerate() != rate:
                raise ValueError("Mixed narration sample rates")
            audio.extend(source.readframes(source.getnframes()))
    narration = folder / "narration.wav"
    write_wav(narration, rate, audio)
    whisper_kwargs = {"initial_prompt": initial_prompt} if initial_prompt else {}
    timing = tts._run_faster_whisper_word_timings(
        narration, folder / "captions.srt", folder / "timings.json", **whisper_kwargs
    )
    cues = []
    end = 0.0
    for word in timing["words"]:
        text = " ".join(word["word"].split())
        start = max(end, word["start"])
        stop = min(len(audio) / (rate * 2), word["end"])
        if text and stop - start >= 0.001:
            end = stop
            cues.append(
                f"{len(cues) + 1}\n{tts._format_srt_timestamp(start)} --> "
                f"{tts._format_srt_timestamp(end)}\n{text}\n"
            )
    if not cues:
        raise ValueError("Whisper returned no word timings")
    (folder / "words.srt").write_text("\n".join(cues), encoding="utf-8")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    lines = {
        int(idx): line
        for idx, line in json.loads(
            (folder / "input.json").read_text(encoding="utf-8")
        ).items()
    }
    generate(folder, lines)
    captions(folder, lines)
