"""Cache verified Commons field recordings, or synthesize local non-musical effects."""

import hashlib
import http.client
import ipaddress
import json
import math
from pathlib import Path
import re
import socket
import ssl
import tempfile
import time
from urllib.parse import urlencode, urlsplit

from .assembly import ensure_rain
from .deadline import Cutoff
from .runtime import CommandFailed, save

CAP = 10_000_000
API = "commons.wikimedia.org"
MEDIA = "upload.wikimedia.org"
LICENSES = {
    "https://creativecommons.org/publicdomain/zero/1.0/": "CC0",
    "https://creativecommons.org/publicdomain/mark/1.0/": "Public Domain",
}
# Requests use fixed terms only. Story text and local paths never leave the machine.
BEDS = {
    "harbor": (r"harbou?r|ship|sea\b|dock|ocean|sail", "waves", "pink", 470),
    "court": (r"court|judge|trial|verdict", "crowd", "brown", 1050),
    "rain": (r"rain|storm|thunder", "rain", "pink", 2500),
    "town": (r"town|village|street|city", "street", "pink", 850),
}
SPOTS = {
    "gavel": (r"gavel|judge|verdict|court", "wood knock"),
    "paper": (r"paper|letter|file|record|document|note|newspaper", "paper rustle"),
    "creak": (r"creak|door|deck|wood|ship", "wood creak"),
    "pop": (r"pop|joke|punchline|surprise", "bubble pop"),
    "riser": (r"twist|reveal|suddenly|but|until|cliffhanger", "wind gust"),
    "whoosh": (r"whoosh|rush|wind|jump", "whoosh"),
}


def checked_host(url, expected):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc != expected or parsed.fragment
            or expected not in {API, MEDIA} or "\\" in url):
        raise ValueError("Untrusted SFX host")
    if expected == MEDIA and (parsed.query or not re.fullmatch(
        r"/wikipedia/commons/[0-9a-f]/[0-9a-f]{2}/[^/]+\.(ogg|oga|wav|flac)",
        parsed.path, re.I,
    )):
        raise ValueError("Unexpected Commons audio path")
    return parsed


def fetch(url, expected, limit, until):
    parsed = checked_host(url, expected)
    addresses = [ipaddress.ip_address(item[4][0]) for item in
                 socket.getaddrinfo(expected, 443, type=socket.SOCK_STREAM)]
    if not addresses or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in addresses):
        raise ValueError("Non-public SFX address")

    def remaining():
        seconds = until - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("SFX request budget exceeded")
        return min(4, seconds)

    # Connect to the vetted numeric address. TLS still verifies the DNS hostname.
    client = http.client.HTTPSConnection(expected, timeout=remaining())
    try:
        with socket.create_connection((str(addresses[0]), 443), timeout=remaining()) as raw:
            client.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=expected)
            client.request("GET", parsed.path + ("?" + parsed.query if parsed.query else ""),
                           headers={"User-Agent": "AlderWickStudio/2.0 (local SFX library)"})
            with client.getresponse() as response:
                mime = response.headers.get_content_type()
                allowed = {"application/json"} if expected == API else {
                    "audio/ogg", "application/ogg", "audio/wav", "audio/x-wav",
                    "audio/flac", "audio/x-flac", "audio/vnd.wave",
                }
                if (response.status != 200 or mime not in allowed
                        or int(response.getheader("Content-Length", "0")) > limit):
                    raise ValueError("Rejected SFX response")
                content = bytearray()
                while len(content) <= limit:
                    remaining()
                    chunk = response.read1(min(65536, limit + 1 - len(content)))
                    if not chunk:
                        return bytes(content)
                    content.extend(chunk)
                raise ValueError("Oversized SFX response")
    finally:
        client.close()


def license_for(meta):
    """Interpret Commons metadata only. Never request a license or deed URL."""
    def field(key):
        return meta.get(key, {}).get("value", "")

    if field("Restrictions") or field("AttributionRequired").lower() != "false":
        return None
    label = field("LicenseShortName").lower()
    link = field("LicenseUrl")
    if label == "public domain" and field("Copyrighted").lower() == "false" and not link:
        return "https://creativecommons.org/publicdomain/mark/1.0/"
    canonical = re.fullmatch(
        r"https?://creativecommons\.org/publicdomain/(zero|mark)/1\.0/?(?:deed\.en)?", link
    )
    if canonical:
        url = f"https://creativecommons.org/publicdomain/{canonical[1]}/1.0/"
        if label == LICENSES[url].lower():
            return url
    return None


def commons(name, until):
    query = BEDS[name][1] if name in BEDS else SPOTS[name][1]
    term = f'"{query}"' if " " in query else query
    params = dict(action="query", format="json", formatversion=2, generator="search",
                  gsrsearch=f'intitle:{term} filetype:audio hastemplate:PD-self|CC-zero -music -song -concert',
                  gsrnamespace=6, gsrlimit=30, prop="imageinfo",
                  iiprop="url|mime|size|sha1|extmetadata",
                  iiextmetadatafilter="LicenseShortName|LicenseUrl|AttributionRequired|Copyrighted|Restrictions")
    data = json.loads(fetch(f"https://{API}/w/api.php?" + urlencode(params), API, 500000, until))
    for page in data["query"]["pages"]:
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        license_url = license_for(meta)
        if (not license_url
                or not 0 < info["size"] <= CAP
                or info["mime"] not in {"audio/ogg", "application/ogg", "audio/wav", "audio/x-wav", "audio/flac", "audio/x-flac"}
                or not re.fullmatch(
                    rf"File:(?:(?:light|heavy|distant|soft|ocean|sea|city|ambient|sound of) )?{re.escape(query)}"
                    r"(?: and (?:thunder|wind|rain)| sound effect| ambience)?(?: [0-9]+)?\.(ogg|oga|flac|wav)",
                    page["title"], re.I,
                )):
            continue
        url = info["url"].partition("?")[0]
        checked_host(url, MEDIA)
        content = fetch(url, MEDIA, CAP, until)
        if (len(content) != info["size"] or not content.startswith((b"OggS", b"RIFF", b"fLaC"))
                or hashlib.sha1(content, usedforsecurity=False).hexdigest() != info["sha1"]):
            raise ValueError("Invalid SFX media")
        return content, dict(source=url, title=page["title"], license=LICENSES[license_url],
                             license_url=license_url, metadata=meta,
                             original_sha256=hashlib.sha256(content).hexdigest())
    raise ValueError("No verified public-domain recording")


SAFE_INPUT = ["-protocol_whitelist", "file", "-format_whitelist", "ogg,wav,flac"]


def verify_audio(ctx, path):
    if path.resolve() != path.absolute() or not path.is_file() or not 0 < path.stat().st_size <= CAP:
        raise ValueError("Invalid sound file")
    probe = json.loads(ctx.run(
        ["ffprobe", "-v", "error", *SAFE_INPUT, "-show_streams", "-show_format", "-of", "json", path],
        timeout=8,
    ))
    streams = probe["streams"]
    duration = float(probe["format"]["duration"])
    if (len(streams) != 1 or streams[0]["codec_type"] != "audio"
            or not streams[0].get("codec_name") or not 0.05 <= duration <= 600):
        raise ValueError("Invalid SFX stream")
    return duration


def generator(name):
    if name in BEDS:
        _, _, color, freq = BEDS[name]
        return f"anoisesrc=c={color}:d=60:seed=183,lowpass=f={freq},tremolo=f=0.3:d=0.27"
    return {
        "gavel": "anoisesrc=c=brown:d=1.1:seed=42,bandpass=f=220:w=150,afade=t=out:d=0.22:curve=exp",
        "paper": "anoisesrc=c=white:d=1.2:seed=17,highpass=f=2300,tremolo=f=11:d=0.9",
        "creak": "anoisesrc=c=pink:d=1.4:seed=51,bandpass=f=530:w=32,vibrato=f=3:d=0.9",
        "pop": "aevalsrc=sin(2*PI*(760*t-1150*t*t))*exp(-22*t):d=1",
        "riser": "anoisesrc=c=pink:d=1.7:seed=18,bandpass=f=1700:w=800,afade=t=in:d=1.4",
        "whoosh": "anoisesrc=c=pink:d=1.2:seed=21,lowpass=f=1300,afade=t=in:d=0.34,afade=t=out:st=0.35:d=0.78",
    }[name]


def render(ctx, name, output, source=None):
    if source:
        duration = min(verify_audio(ctx, source), 60 if name in BEDS else 1.7)
        if duration < (3 if name in BEDS else 0.08):
            raise ValueError("Recording too short")
        inputs = [*SAFE_INPUT, "-i", source]
    else:
        inputs = ["-f", "lavfi", "-i", generator(name)]
        duration = 60 if name in BEDS else 1.7
    fade = min(0.08, duration / 4)
    filters = (f"atrim=duration={duration},afade=t=in:d=0.005,"
               f"afade=t=out:st={duration-fade}:d={fade},loudnorm=I=-16:TP=-2:LRA=7")
    ctx.run(["ffmpeg", "-nostdin", "-v", "error", "-n", *inputs, "-map", "0:a:0",
             "-map_metadata", "-1", "-af", filters, "-ar", "48000", "-ac", "1",
             "-c:a", "pcm_s16le", output], timeout=25)
    verify_audio(ctx, output)


INVALID = (OSError, ValueError, TypeError, AttributeError, IndexError, KeyError,
           http.client.HTTPException, CommandFailed)


def sound(ctx, name, until):
    if name not in BEDS and name not in SPOTS:
        raise ValueError("Unknown sound effect")
    cache = ctx.root / "assets/sfx_cache"
    if cache.resolve() != cache.absolute():
        raise ValueError("Unsafe sound cache")
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "licenses.json"
    if manifest.is_symlink():
        raise ValueError("Unsafe sound manifest")
    records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    path = cache / f"{name}.wav"
    record = records.get(name, {})
    if path.is_symlink():
        raise ValueError("Unsafe cached sound")
    try:
        if record.get("source") != "procedural":
            checked_host(record["source"], MEDIA)
            if (license_for(record["metadata"]) != record["license_url"]
                    or LICENSES[record["license_url"]].casefold() != record["license"].casefold()):
                raise ValueError("Unverified cache license")
        elif record["license"] != "Original synthesis":
            raise ValueError("Invalid procedural sound record")
        verify_audio(ctx, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]:
            return path
    except Cutoff:
        raise
    except INVALID:
        pass
    with tempfile.TemporaryDirectory(dir=cache, ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        try:
            if time.monotonic() >= until:
                raise TimeoutError("Offline effects")
            content, record = commons(name, until)
            source = folder / "recording"
            source.write_bytes(content)
            candidate = folder / "converted.wav"
            render(ctx, name, candidate, source)
        except Cutoff:
            raise
        except INVALID:
            ctx.check()
            if name == "rain":
                return ensure_rain(ctx.root)
            record = {"source": "procedural", "license": "Original synthesis"}
            candidate = folder / "generated.wav"
            render(ctx, name, candidate)
        record["sha256"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
        candidate.replace(path)
        records[name] = record
        save(manifest, records)
    return path


def plan(ctx, ep):
    try:
        file = ctx.folder / "audio/timings.json"
        words = (json.loads(file.read_text(encoding="utf-8"))["words"]
                 if file.resolve() == file.absolute() and file.stat().st_size <= 1000000 else [])
        timings = [(float(w["start"]), str(w["word"]).lower()) for w in words]
    except INVALID:
        timings = []
    town = ep.story_lane == "original_format"
    texts = [f"{s.phase} {s.motion_prompt} {s.voice_line}".lower() for s in ep.scenes]
    bed = next((name for name, (pattern, *_) in BEDS.items() if re.search(pattern, " ".join(texts))),
               "town" if town else "rain")
    yield bed, 0.0
    elapsed = 0.0
    spots = []
    for index, (text, scene) in enumerate(zip(texts, ep.scenes, strict=True)):
        end = elapsed + scene.duration_sec
        match = next((key for key, (pattern, _) in SPOTS.items() if re.search(r"\b(" + pattern + r")\b", text)), None)
        if match or index:
            accent = "pop" if town else "riser"
            name = match or (accent if index % 2 else "whoosh")
            pattern = SPOTS[name][0]
            beat = next((t for t, word in timings if elapsed <= t < end - 0.15 and re.search(pattern, word)), elapsed)
            spots.append((not match, name, beat))
        elapsed = end
    for fraction, name in [(0.65, "pop" if town else "riser"), (0.15, "whoosh")]:
        if len(spots) < 2:
            spots.append((True, name, max(0, elapsed * fraction)))
    for _, name, beat in sorted(sorted(spots, key=lambda x: x[0])[:5], key=lambda x: x[2]):
        if math.isfinite(beat):
            yield name, beat


def cues_for(ctx, ep):
    until = time.monotonic() + min(18, max(0, ctx.remaining() - 120)) if not ctx.dry else 0
    cues = []
    paths = {}
    for name, start in plan(ctx, ep):
        ctx.check()
        if name not in paths:
            paths[name] = sound(ctx, name, until)
        bed = name in BEDS
        cues.append(dict(path=str(paths[name]), name=name, kind="bed" if bed else "spot",
                         start=start, gain_db=-24 if bed else -16))
    return cues
