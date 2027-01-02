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
    "harbor": (r"harbou?r|ship|sea\b|dock|ocean|sail", "waves", "pink", 470, -24),
    "court": (r"court|judge|trial|verdict", "crowd", "brown", 1050, -24),
    "rain": (r"rain|storm|thunder", "rain", "pink", 2500, -24),
    "town": (r"town|village|street|city", "street", "pink", 850, -24),
    "tension_drone": (r"twist|reveal|belfry|shadow|midnight|tower", None, "brown", 220, -25),
}
# (pattern, commons_query_or_None, default_gain_db)
SPOTS = {
    "sparks": (r"sparks?|electric|lightning|shatter|flash", None, -8),
    "metal_clang": (r"wrench|iron|metal|clang|bolt|lock|gear|chains?|shove", None, -8),
    "power_down": (r"streetlamp|lights?\s+out|extinguish|dies|power|blackout", None, -7),
    "footstep_heavy": (r"footsteps?|stomps?|thuds?|boots?|strides?|heavy steps?", None, -7),
    "sub_drop": (r"shake|massive|colossal|shadow|cliffhanger|violently|shock", None, -7),
    "gavel": (r"gavel|judge|verdict|court", "wood knock", -8),
    "paper": (r"paper|letter|file|record|document|note|newspaper|blueprints?|scratched|words", "paper rustle", -10),
    "creak": (r"creak|door|deck|wood|ship|hinge|floorboard|belfry", "wood creak", -9),
    "tick": (r"clock|watch|midnight|minute|second|tower|tick|hour", None, -10),
    "pop": (r"pop|joke|punchline|surprise", None, -9),
    "riser": (r"twist|reveal|suddenly|until|early|warning", None, -9),
    "whoosh": (r"whoosh|rush|wind|jump|bolts?|sprints?|run", "whoosh", -10),
}
BED_GAIN_RANGE = (-26.0, -22.0)
SPOT_GAIN_RANGE = (-10.0, -6.0)
MAX_SPOT_REPEATS = 2
CURATED_CC0_FILES = {
    "metal_clang": "File:Metal cabinet door jarring.ogg",
    "creak": "File:Door handle creaking.ogg",
    "sparks": "File:Aggressive electric buzzing.ogg",
    "sub_drop": "File:Storm thunderbolts.ogg",
    "tick": "File:Clock ticking.ogg",
    "footstep_heavy": "File:Dull thud.ogg",
    "power_down": "File:Clickick switch.ogg",
    "paper": "File:Turning a page.ogg",
    "gavel": "File:Knocking on wood or door.ogg",
    "town": "File:Rain and thunder (1).ogg",
    "tension_drone": "File:Rain and thunder (1).ogg",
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
                    raise ValueError(f"Rejected SFX response: status={response.status} mime={mime}")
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
    if not query:
        raise ValueError("Procedural-only SFX")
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
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    duration = float(probe["format"]["duration"])
    if (len(audio_streams) != 1 or video_streams
            or not audio_streams[0].get("codec_name") or not 0.05 <= duration <= 600):
        raise ValueError("Invalid SFX stream")
    return duration


def generator(name):
    if name == "tension_drone":
        return (
            "aevalsrc=0.45*sin(2*PI*(52+2*sin(2*PI*0.11*t))*t)"
            "+0.28*sin(2*PI*(78+0.4*t)*t)"
            "+0.18*sin(2*PI*104.3*t):s=48000:d=60,"
            "lowpass=f=240,tremolo=f=0.18:d=0.35"
        )
    if name == "town":
        # Rich nocturnal wind + distant stone-square rumble (no harsh static).
        return (
            "anoisesrc=c=brown:d=60:seed=183:r=48000,"
            "lowpass=f=420,highpass=f=55,tremolo=f=0.16:d=0.42"
        )
    if name in BEDS:
        _, _, color, freq, _ = BEDS[name]
        return f"anoisesrc=c={color}:d=60:seed=183:r=48000,lowpass=f={freq},tremolo=f=0.3:d=0.27"
    return {
        "gavel": "anoisesrc=c=brown:d=0.9:seed=42:r=48000,bandpass=f=210:w=140,afade=t=out:d=0.22:curve=exp",
        "paper": "anoisesrc=c=white:d=0.9:seed=17:r=48000,highpass=f=2400,tremolo=f=11:d=0.9,afade=t=out:st=0.55:d=0.35",
        "creak": (
            "aevalsrc=(0.45*sin(2*PI*(165+32*sin(2*PI*4.5*t))*t)"
            "+0.30*sin(2*PI*(340+65*sin(2*PI*3.1*t))*t))"
            "*exp(-1.7*t)*(0.55+0.45*sin(2*PI*18*t)):s=48000:d=1.3,"
            "bandpass=f=420:w=320"
        ),
        "sparks": (
            "anoisesrc=c=white:d=0.85:seed=73:r=48000,"
            "highpass=f=1900,lowpass=f=9000,"
            "tremolo=f=34:d=0.92,afade=t=in:d=0.01,afade=t=out:st=0.18:d=0.65:curve=exp"
        ),
        "metal_clang": (
            "aevalsrc=(0.55*sin(2*PI*412*t)*exp(-4.2*t)"
            "+0.42*sin(2*PI*673*t)*exp(-5.5*t)"
            "+0.30*sin(2*PI*1187*t)*exp(-7.0*t)"
            "+0.18*sin(2*PI*1890*t)*exp(-9.5*t)):s=48000:d=1.4,"
            "lowpass=f=3800"
        ),
        "power_down": (
            "aevalsrc=0.75*sin(2*PI*(240*exp(-2.8*t)+34)*t)*exp(-2.1*t):s=48000:d=1.2,"
            "lowpass=f=1200"
        ),
        "sub_drop": (
            "aevalsrc=0.92*sin(2*PI*(118*exp(-2.4*t)+36)*t)*exp(-1.6*t):s=48000:d=1.6,"
            "lowpass=f=220"
        ),
        "footstep_heavy": (
            "aevalsrc=0.90*sin(2*PI*(95*exp(-5.0*t)+38)*t)*exp(-3.2*t):s=48000:d=1.0,"
            "lowpass=f=180"
        ),
        "tick": (
            "aevalsrc=(0.70*sin(2*PI*1420*t)*exp(-58*t)"
            "+0.40*sin(2*PI*480*t)*exp(-32*t)):s=48000:d=0.55"
        ),
        "pop": (
            "aevalsrc=0.70*sin(2*PI*(290*exp(-12*t)+55)*t)*exp(-16*t):s=48000:d=0.45"
        ),
        "riser": (
            "aevalsrc=(0.40*sin(2*PI*(90+260*t*t)*t)"
            "+0.28*sin(2*PI*(135+390*t*t)*t)):s=48000:d=1.6,"
            "lowpass=f=1800,afade=t=in:d=1.35:curve=qsin,afade=t=out:st=1.42:d=0.18"
        ),
        "whoosh": (
            "anoisesrc=c=pink:d=1.1:seed=21:r=48000,"
            "bandpass=f=680:w=520,afade=t=in:d=0.26,afade=t=out:st=0.28:d=0.78"
        ),
    }[name]


def render(ctx, name, output, source=None):
    if source:
        duration = min(verify_audio(ctx, source), 60 if name in BEDS else 1.7)
        if duration < (3 if name in BEDS else 0.08):
            raise ValueError("Recording too short")
        inputs = [*SAFE_INPUT, "-i", source]
    else:
        inputs = ["-f", "lavfi", "-i", generator(name)]
        duration = 60 if name in BEDS else 1.6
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
    query = BEDS[name][1] if name in BEDS else SPOTS[name][1]
    with tempfile.TemporaryDirectory(dir=cache, ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        try:
            if not query or time.monotonic() >= until:
                raise TimeoutError("Offline effects")
            content, record = commons(name, until)
            source = folder / "recording"
            source.write_bytes(content)
            candidate = folder / "converted.wav"
            render(ctx, name, candidate, source)
            record["source_kind"] = "cc0_cached"
        except Cutoff:
            raise
        except INVALID:
            ctx.check()
            if name == "rain":
                return ensure_rain(ctx.root)
            record = {
                "source": "procedural",
                "source_kind": "procedural_fallback",
                "license": "Original synthesis",
            }
            candidate = folder / "generated.wav"
            render(ctx, name, candidate)
        record["sha256"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
        candidate.replace(path)
        records[name] = record
        save(manifest, records)
    return path


def seed_cc0_foley(ctx, mapping=None, *, delay_sec: float = 1.5):
    """Fetch curated CC0/Public-Domain Foley files from Wikimedia Commons in one batched API call."""
    mapping = mapping or CURATED_CC0_FILES
    cache = ctx.root / "assets/sfx_cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "licenses.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    unique_titles = sorted(set(mapping.values()))
    until = time.monotonic() + 120
    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "titles": "|".join(unique_titles), "prop": "imageinfo",
        "iiprop": "url|mime|size|sha1|extmetadata",
        "iiextmetadatafilter": "LicenseShortName|LicenseUrl|AttributionRequired|Copyrighted|Restrictions",
    }
    data = json.loads(fetch(f"https://{API}/w/api.php?" + urlencode(params), API, 500000, until))
    by_title = {}
    for page in data.get("query", {}).get("pages", []):
        if page.get("missing"):
            continue
        by_title[page["title"]] = page

    results = {}
    downloaded = {}
    for name, title in mapping.items():
        page = by_title.get(title) or by_title.get(title.replace("_", " "))
        if not page:
            results[name] = {"status": "missing_on_commons", "title": title}
            continue
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        license_url = license_for(meta)
        if not license_url:
            # Accept PD-pdsounds.org when Copyrighted=False or Public domain label without restrictions.
            label = str(meta.get("LicenseShortName", {}).get("value", "")).lower()
            if not meta.get("Restrictions", {}).get("value") and ("public domain" in label or "cc0" in label):
                license_url = (
                    "https://creativecommons.org/publicdomain/zero/1.0/"
                    if "cc0" in label else "https://creativecommons.org/publicdomain/mark/1.0/"
                )
        if not license_url:
            results[name] = {"status": "rejected_license", "title": title, "meta": meta}
            continue
        url = info["url"].partition("?")[0]
        checked_host(url, MEDIA)
        try:
            if url not in downloaded:
                if downloaded:
                    time.sleep(delay_sec)
                content = fetch(url, MEDIA, CAP, time.monotonic() + 30)
                if (len(content) != info["size"] or not content.startswith((b"OggS", b"RIFF", b"fLaC"))
                        or hashlib.sha1(content, usedforsecurity=False).hexdigest() != info["sha1"]):
                    results[name] = {"status": "invalid_media", "title": title}
                    continue
                downloaded[url] = content
            content = downloaded[url]
            with tempfile.TemporaryDirectory(dir=cache, ignore_cleanup_errors=True) as tmp:
                folder = Path(tmp)
                src = folder / "recording"
                src.write_bytes(content)
                out = folder / "converted.wav"
                render(ctx, name, out, src)
                dest = cache / f"{name}.wav"
                sha = hashlib.sha256(out.read_bytes()).hexdigest()
                out.replace(dest)
        except Cutoff:
            raise
        except INVALID as exc:
            results[name] = {"status": "failed", "title": title, "error": f"{type(exc).__name__}: {exc}"}
            continue
        records[name] = {
            "source": url,
            "source_kind": "cc0_cached",
            "title": page["title"],
            "license": LICENSES[license_url],
            "license_url": license_url,
            "metadata": meta,
            "original_sha256": hashlib.sha256(content).hexdigest(),
            "sha256": sha,
        }
        save(manifest, records)
        results[name] = {"status": "seeded", "title": page["title"], "license": LICENSES[license_url]}
    return results


def _clamp_gain(name, gain_db):
    lo, hi = BED_GAIN_RANGE if name in BEDS else SPOT_GAIN_RANGE
    default = BEDS[name][4] if name in BEDS else SPOTS[name][2]
    try:
        val = float(gain_db)
    except (TypeError, ValueError):
        val = float(default)
    if not math.isfinite(val):
        val = float(default)
    return round(max(lo, min(hi, val)), 1)


def _load_timings(ctx, timings):
    if timings is not None:
        return [(float(w["start"]), str(w["word"]).lower()) for w in timings]
    try:
        file = ctx.folder / "audio/timings.json"
        words = (json.loads(file.read_text(encoding="utf-8"))["words"]
                 if file.resolve() == file.absolute() and file.stat().st_size <= 1_000_000 else [])
        return [(float(w["start"]), str(w["word"]).lower()) for w in words]
    except INVALID:
        return []


def plan(ctx, ep, *, timings=None, scene_offsets=None):
    """Yield (sfx_name, start_sec, gain_db) with varied noir cues locked to word times."""
    words = _load_timings(ctx, timings)
    town = getattr(ep, "story_lane", "verified_case") == "original_format"
    texts = [
        f"{getattr(s, 'phase', '')} {getattr(s, 'motion_prompt', '')} {getattr(s, 'voice_line', '')}".lower()
        for s in ep.scenes
    ]
    full_text = " ".join(texts)
    bed = next(
        (name for name, (pattern, *_) in BEDS.items() if name != "tension_drone" and re.search(pattern, full_text)),
        "town" if town else "rain",
    )
    yield bed, 0.0, BEDS[bed][4]

    offsets = list(scene_offsets) if scene_offsets is not None else []
    if len(offsets) != len(ep.scenes):
        offsets = []
        acc = 0.0
        for scene in ep.scenes:
            offsets.append((acc, acc + float(scene.duration_sec)))
            acc += float(scene.duration_sec)
    total = offsets[-1][1] if offsets else 0.0

    # Add a low rising tension drone starting at the midpoint/twist scene when atmospheric.
    if len(ep.scenes) >= 3 and re.search(BEDS["tension_drone"][0], full_text):
        twist_idx = next(
            (i for i, s in enumerate(ep.scenes) if re.search(r"twist|reveal|cliffhanger", s.phase, re.I)),
            len(ep.scenes) // 2,
        )
        yield "tension_drone", round(offsets[twist_idx][0], 3), BEDS["tension_drone"][4]

    candidates = []
    spot_counts = {}
    for index, (text, (start, end)) in enumerate(zip(texts, offsets, strict=True)):
        scene_dur = max(0.2, end - start)
        # Prefer specific physical/dramatic matches over generic transitions.
        matched = [
            key for key, (pattern, _, _) in SPOTS.items()
            if key != "pop" and re.search(r"\b(" + pattern + r")\b", text)
            and spot_counts.get(key, 0) < MAX_SPOT_REPEATS
        ]
        if matched:
            chosen = matched[0]
            pattern = SPOTS[chosen][0]
            beat = next(
                (t for t, word in words if start <= t < end - 0.12 and re.search(pattern, word)),
                start + min(0.35, scene_dur * 0.25),
            )
            spot_counts[chosen] = spot_counts.get(chosen, 0) + 1
            prio = 0 if chosen in {"sub_drop", "footstep_heavy", "power_down", "sparks", "metal_clang", "gavel"} else 1
            candidates.append((prio, chosen, round(beat, 3), SPOTS[chosen][2]))
            # Allow a second peak hit in climax/twist scenes if another distinct physical cue matches.
            if len(matched) > 1 and re.search(r"twist|cliffhanger|reveal", ep.scenes[index].phase, re.I):
                second = matched[1]
                if spot_counts.get(second, 0) < MAX_SPOT_REPEATS:
                    pat2 = SPOTS[second][0]
                    beat2 = next(
                        (t for t, word in words if start <= t < end - 0.12 and re.search(pat2, word)),
                        start + scene_dur * 0.55,
                    )
                    if abs(beat2 - beat) >= 0.9:
                        spot_counts[second] = spot_counts.get(second, 0) + 1
                        prio2 = 0 if second in {"sub_drop", "footstep_heavy", "power_down", "sparks", "metal_clang", "gavel"} else 1
                        candidates.append((prio2, second, round(beat2, 3), SPOTS[second][2]))
        elif index:
            fallback_order = ["whoosh", "riser", "sub_drop", "tick"]
            chosen = next((k for k in fallback_order if spot_counts.get(k, 0) < MAX_SPOT_REPEATS), "whoosh")
            spot_counts[chosen] = spot_counts.get(chosen, 0) + 1
            candidates.append((2, chosen, round(start, 3), SPOTS[chosen][2]))

    for fallback_frac, name in ((0.18, "whoosh"), (0.68, "sub_drop")):
        if len(candidates) < 2 and total > 0:
            candidates.append((2, name, round(max(0.0, total * fallback_frac), 3), SPOTS[name][2]))

    selected = sorted(sorted(candidates, key=lambda x: (x[0], x[2]))[:8], key=lambda x: x[2])
    for _, name, beat, gain_db in selected:
        if math.isfinite(beat) and 0.0 <= beat <= max(0.0, total - 0.05):
            yield name, beat, gain_db


def _sanitize_director_cues(director_cues, total_duration):
    beds, spots, counts = [], [], {}
    for item in director_cues:
        name = str(item.get("name", "")).strip()
        if name not in BEDS and name not in SPOTS:
            continue
        start = float(item.get("start_sec", item.get("start", 0.0)))
        if not math.isfinite(start) or start < 0:
            continue
        if total_duration > 0 and start > max(0.0, total_duration - 0.05):
            start = max(0.0, total_duration - 0.5)
        gain_db = _clamp_gain(name, item.get("gain_db"))
        if name in BEDS:
            beds.append((name, round(start, 3), gain_db))
        else:
            if counts.get(name, 0) >= MAX_SPOT_REPEATS:
                continue
            counts[name] = counts.get(name, 0) + 1
            spots.append((name, round(start, 3), gain_db))
    if not beds:
        beds.append(("rain", 0.0, -24.0))
    return beds[:2] + sorted(spots, key=lambda x: x[1])[:10]


def cues_for(ctx, ep, *, timings=None, scene_offsets=None, director_cues=None):
    until = time.monotonic() + min(18, max(0, ctx.remaining() - 120)) if not ctx.dry else 0
    total = scene_offsets[-1][1] if scene_offsets else sum(float(s.duration_sec) for s in ep.scenes)
    entries = (
        _sanitize_director_cues(director_cues, total)
        if director_cues
        else list(plan(ctx, ep, timings=timings, scene_offsets=scene_offsets))
    )
    cues = []
    paths = {}
    for name, start, gain_db in entries:
        ctx.check()
        if name not in paths:
            paths[name] = sound(ctx, name, until)
        bed = name in BEDS
        cues.append(dict(
            path=str(paths[name]), name=name, kind="bed" if bed else "spot",
            start=start, gain_db=gain_db,
        ))
    return cues
