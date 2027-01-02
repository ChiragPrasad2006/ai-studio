import hashlib
import io
import json
import math
import socket
import struct
import time
from types import SimpleNamespace
from unittest.mock import Mock
import wave

import pytest

from pipeline import sfx_library as sfx
from pipeline.runner import ManualLimit
from pipeline.runtime import Runtime, save


def recording():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 10))) for i in range(20000)))
    return stream.getvalue()


def metadata(content, label="CC0"):
    info = {
        "size": len(content), "url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/Whoosh.wav",
        "mime": "audio/wav", "sha1": hashlib.sha1(content, usedforsecurity=False).hexdigest(),
        "extmetadata": {
            "LicenseUrl": {"value": "http://creativecommons.org/publicdomain/zero/1.0/deed.en"},
            "LicenseShortName": {"value": label}, "AttributionRequired": {"value": "false"},
        },
    }
    return json.dumps({"query": {"pages": [{"title": "File:Whoosh.wav", "imageinfo": [info]}]}}).encode()


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", Mock(side_effect=AssertionError("No live web calls")))
    runtime = Runtime(tmp_path, tmp_path, ManualLimit(), dry=True)
    yield runtime
    runtime.close()


def test_cc0_lookup_verified_cache_and_offline_regeneration(ctx, monkeypatch):
    content = recording()
    fetch = Mock(side_effect=[metadata(content), content])
    monkeypatch.setattr(sfx, "fetch", fetch)
    deadline = time.monotonic() + 30
    path = sfx.sound(ctx, "whoosh", deadline)
    assert 1 <= sfx.verify_audio(ctx, path) <= 1.7
    log = path.parent / "licenses.json"
    record = json.loads(log.read_text())["whoosh"]
    assert record["license"] == "CC0"
    assert record["original_sha256"] == hashlib.sha256(content).hexdigest()
    assert sfx.sound(ctx, "whoosh", deadline) == path
    assert fetch.call_count == 2
    path.write_bytes(b"corrupt")
    fetch.side_effect = OSError("offline")
    assert sfx.sound(ctx, "whoosh", deadline) == path
    assert json.loads(log.read_text())["whoosh"]["source"] == "procedural"
    assert fetch.call_count == 3


@pytest.mark.parametrize("bad", ["CC BY", "size", "executable", "unsafe"])
def test_license_and_size_precede_download(ctx, monkeypatch, bad):
    content = b"MZ" if bad == "executable" else recording()
    meta = json.loads(metadata(content, "CC BY" if bad == "CC BY" else "CC0"))
    info = meta["query"]["pages"][0]["imageinfo"][0]
    if bad == "size":
        info["size"] = sfx.CAP + 1
    if bad == "unsafe":
        info["url"] = "https://127.0.0.1/whoosh.wav"
    fetch = Mock(side_effect=[json.dumps(meta), content])
    monkeypatch.setattr(sfx, "fetch", fetch)
    with pytest.raises(ValueError):
        sfx.commons("whoosh", time.monotonic() + 5)
    assert fetch.call_count == (2 if bad == "executable" else 1)


def test_unsafe_dns_and_stream_rejected(ctx, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(None, None, None, None, ("::1", 443))])
    with pytest.raises(ValueError, match="Non-public"):
        sfx.fetch("https://commons.wikimedia.org/w/api.php", sfx.API, 100, time.monotonic() + 5)
    path = ctx.folder / "audio.wav"
    path.write_bytes(recording())
    ctx.run = Mock(return_value=json.dumps({
        "streams": [{"codec_type": "video", "codec_name": "h264"}], "format": {"duration": "1"},
    }))
    with pytest.raises(ValueError, match="stream"):
        sfx.verify_audio(ctx, path)
    assert ctx.run.call_args.args[0][0] == "ffprobe"


def test_rejects_streaming_overflow_and_redirects(ctx, monkeypatch):
    from email.message import Message
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(None, None, None, None, ("1.1.1.1", 443))])
    from unittest.mock import MagicMock
    monkeypatch.setattr(socket, "create_connection", MagicMock())
    tls = Mock()
    monkeypatch.setattr(sfx.ssl, "create_default_context", lambda: tls)
    client = MagicMock()
    monkeypatch.setattr(sfx.http.client, "HTTPSConnection", lambda *a, **kw: client)
    response = client.getresponse.return_value.__enter__.return_value
    response.headers = Message()
    response.headers["Content-Type"] = "audio/ogg"
    response.getheader.return_value = "0"
    url = "https://upload.wikimedia.org/wikipedia/commons/4/42/Rain.ogg"
    response.status = 302
    with pytest.raises(ValueError, match="Rejected"):
        sfx.fetch(url, sfx.MEDIA, 4, time.monotonic() + 4)
    response.read1.assert_not_called()
    response.status = 200
    response.read1.side_effect = [b"OggS", b"x"]
    with pytest.raises(ValueError, match="Oversized"):
        sfx.fetch(url, sfx.MEDIA, 4, time.monotonic() + 4)
    assert socket.create_connection.call_args.args[0] == ("1.1.1.1", 443)
    assert tls.wrap_socket.call_args.kwargs["server_hostname"] == sfx.MEDIA


def test_caption_beats_and_lane_selection(ctx, monkeypatch):
    save(ctx.folder / "audio/timings.json", {"words": [{"word": "gavel", "start": 5.52}]})
    ep = SimpleNamespace(story_lane="verified_case", scenes=[
        SimpleNamespace(phase="Static", motion_prompt="harbor wind", voice_line="One", duration_sec=5),
        SimpleNamespace(phase="Reveal", motion_prompt="", voice_line="The gavel fell", duration_sec=5),
        SimpleNamespace(phase="Twist", motion_prompt="", voice_line="But the paper...", duration_sec=5),
    ])
    monkeypatch.setattr(sfx, "sound", lambda ctx, name, until: ctx.root / f"{name}.wav")
    cues = sfx.cues_for(ctx, ep)
    beds = [(x["name"], x["start"], x["gain_db"]) for x in cues if x["kind"] == "bed"]
    spots = [(x["name"], x["start"], x["gain_db"]) for x in cues if x["kind"] == "spot"]
    assert beds[0] == ("harbor", 0, -24)
    assert all(-26 <= g <= -22 for _, _, g in beds)
    assert all(-10 <= g <= -6 for _, _, g in spots)
    assert ("gavel", 5.52, -8) in spots
    assert any(name == "paper" for name, _, _ in spots)

    ep.story_lane = "original_format"
    ep.scenes = [
        SimpleNamespace(phase="Static", motion_prompt="town clock tower", voice_line="Seven minutes fast.", duration_sec=5),
        SimpleNamespace(phase="Twist", motion_prompt="sparks wrench", voice_line="Gears violently shove.", duration_sec=5),
        SimpleNamespace(phase="Cliffhanger", motion_prompt="streetlamp dies", voice_line="Massive footsteps shake.", duration_sec=5),
    ]
    cues_of = sfx.cues_for(ctx, ep)
    names_of = [c["name"] for c in cues_of]
    assert "town" in names_of
    assert "tension_drone" in names_of
    assert "pop" not in names_of
    spot_names = [c["name"] for c in cues_of if c["kind"] == "spot"]
    assert any(n in spot_names for n in ("sparks", "metal_clang", "power_down", "sub_drop"))
    assert all(spot_names.count(n) <= sfx.MAX_SPOT_REPEATS for n in set(spot_names))
