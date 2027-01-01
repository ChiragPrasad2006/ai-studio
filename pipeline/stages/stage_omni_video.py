"""Stateless per-scene Gemini Videos (Omni) adapter with Wan 2.2 fallback."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import tempfile
from typing import Annotated, Literal

from PIL import Image
from pydantic import Field, model_validator

from pipeline.deadline import Cutoff
from pipeline.runtime import CommandFailed, StageError, save
from pipeline.schemas import Record
from pipeline.supervised_ui import UIError, desktop
from . import stage_audio_video as wan
from .stage_gemini_script import TRANSIENT_GEMINI_ERROR, close_gemini, launch_gemini

PROFILE = "qwen35_9b_q8_86k"
SCENE_SECONDS = 10
MIN_RAW_SECONDS = 4.0
MAX_RAW_SECONDS = 12.0
MAX_ATTEMPTS = 2
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
QUOTA = re.compile(
    r"\b(?:daily (?:video (?:generation )?)?limit (?:reached|exceeded)|"
    r"quota (?:has been )?(?:reached|exceeded)|out of (?:video )?credits|"
    r"reached your (?:daily )?(?:video (?:generation )?)?limit|"
    r"limit for generating videos|try again tomorrow|"
    r"can['\u2019]t generate more videos)\b",
    re.I,
)
Label = Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[^\x00-\x1f]+$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class OmniQuota(UIError):
    pass


class OmniRetryable(UIError):
    """Verified pre-submit transient state. The remote job was never requested."""


class Selectors(Record):
    window: Literal["Omni", "Gemini"]
    mode: Label
    new_scene: Label
    composer: Label
    attachment: Label
    generate: Label
    generating: Label
    download: Label
    sidebar_expand: Label | None = None
    tools_button: Label | None = None
    create_video_item: Label | None = None
    deselect_images: Label | None = None
    aspect_ratio_prefix: Label | None = None
    aspect_ratio_portrait: Label | None = None
    format_prefix: Label | None = None
    format_video: Label | None = None
    retryable: Label | None = None

    @model_validator(mode="after")
    def validate_labels(self):
        if not re.search(r"\b(?:Omni|Videos?)\b", self.mode, re.I):
            raise ValueError("Videos/Omni mode label is required")
        if self.aspect_ratio_prefix and not self.aspect_ratio_portrait:
            raise ValueError("Portrait aspect ratio label is required")
        if self.format_prefix and not self.format_video:
            raise ValueError("Video format label is required")
        return self


class Receipt(Record):
    input_sha256: Digest
    attempts: int = Field(ge=1, le=MAX_ATTEMPTS)
    submitted: bool = False
    clip_sha256: Digest | None = None


class OmniState(Record):
    version: Literal[1] = 1
    profile_id: Literal["qwen35_9b_q8_86k"] = PROFILE
    fallback: Literal["unavailable", "quota", "interrupted", "failed"] | None = None
    scenes: dict[str, Receipt] = Field(default_factory=dict, max_length=20)


@dataclass(frozen=True)
class SceneTask:
    keyframe: Path
    motion_prompt: str


def read_record(path, model):
    try:
        if (
            path.absolute() != path.resolve(strict=True)
            or not path.is_file()
            or path.stat().st_size > 32768
        ):
            raise UIError("Unexpected Omni configuration or checkpoint")
        return model.model_validate_json(path.read_bytes(), strict=True)
    except (OSError, ValueError):
        raise UIError("Omni configuration or checkpoint unavailable") from None


def scene_task(ctx, scene):
    expected = f"assets/keyframe_{scene.idx:03d}.png"
    path = ctx.folder / expected
    try:
        if scene.keyframe_path != expected or path.absolute() != path.resolve(
            strict=True
        ):
            raise ValueError("Unexpected keyframe path")
        with Image.open(path) as image:
            if image.format != "PNG" or min(image.size) < 720:
                raise ValueError("Invalid keyframe PNG")
            image.verify()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise StageError("VIDEO_INPUT_INVALID", "Invalid scene keyframe") from None
    if not math.isfinite(scene.duration_sec) or scene.duration_sec <= 0:
        raise StageError("VIDEO_INPUT_INVALID", "Invalid scene narration duration")
    return SceneTask(
        path,
        f"Generate one {SCENE_SECONDS}-second vertical 9:16 shot from the attached "
        "keyframe. Preserve character identity and composition. Output silent video. "
        f"Motion direction: {' '.join(scene.motion_prompt.split())}",
    )


def offer_keyframe(handle, path):
    """Offer only the validated current PNG as a standard Windows file paste."""
    try:
        from pywintypes import error as Win32Error
        import win32clipboard as clipboard
        import win32gui
    except ImportError:
        raise UIError("Omni file paste support is unavailable") from None
    if win32gui.GetForegroundWindow() != handle:
        raise UIError("Omni lost focus before file paste")
    drop = struct.pack("<IiiII", 20, 0, 0, 0, 1)
    drop += str(path).encode("utf-16-le") + b"\x00\x00\x00\x00"
    try:
        clipboard.OpenClipboard(handle)
        try:
            clipboard.EmptyClipboard()
            clipboard.SetClipboardData(clipboard.CF_HDROP, drop)
        finally:
            clipboard.CloseClipboard()
    except Win32Error:
        raise OmniRetryable("Could not offer the Omni keyframe") from None


def new_downloads(folder, before):
    try:
        found = [
            p
            for p in folder.iterdir()
            if p.suffix.lower() == ".mp4" and p not in before
        ]
        if len(found) > 1:
            raise UIError("Ambiguous Omni downloads")
        if found:
            path = found[0]
            if (
                path.resolve(strict=True) != folder / path.name
                or not path.is_file()
                or path.stat().st_size > MAX_DOWNLOAD_BYTES
            ):
                raise UIError("Unexpected Omni download")
            return path
    except OSError:
        raise UIError("Omni Downloads folder unavailable") from None
    return None


def download_baseline(folder):
    try:
        if folder != folder.resolve(strict=True) or not folder.is_dir():
            raise UIError("Unexpected Omni Downloads folder")
        return set(folder.iterdir())
    except OSError:
        raise UIError("Omni Downloads folder unavailable") from None


def collect_download(ctx, source, target):
    try:
        stat = source.stat()
        with source.open("rb") as stream:
            if stream.read(8)[4:] != b"ftyp":
                raise UIError("Omni download is not an MP4")
        shutil.copyfile(source, target)
        final = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
            raise UIError("Omni download changed during intake")
    except OSError:
        raise UIError("Could not read the Omni download") from None
    ctx.check()


def _transient_count(view, retryable):
    return sum(
        1
        for item in view.text
        if (retryable and retryable.casefold() in item.casefold())
        or TRANSIENT_GEMINI_ERROR.search(item)
    )


def _download_button(view, download_label):
    choices = [
        c
        for c in view.controls
        if c.role == "button" and c.name in {download_label, "Download"}
    ]
    return choices[-1] if choices else None


def _is_generating(view, generating_label):
    return bool(({generating_label, "Stop response", "Stop generating"} & view.text))


def _ensure_videos_mode(ui, selectors, check_health):
    view = ui.snapshot()
    check_health(view, can_retry=True)
    # Expand sidebar if collapsed so New chat is reachable.
    if not any(c.name == selectors.new_scene for c in view.controls):
        if selectors.sidebar_expand and any(
            c.name == selectors.sidebar_expand for c in view.controls
        ):
            view = ui.click(
                selectors.sidebar_expand,
                lambda v: any(c.name == selectors.new_scene for c in v.controls),
            )
    if any(c.name == selectors.new_scene for c in view.controls):
        view = ui.click(
            selectors.new_scene,
            lambda v: any(c.name == selectors.composer for c in v.controls),
            require=lambda v: (
                check_health(v, can_retry=True)
                and not _is_generating(v, selectors.generating)
            ),
        )
    if selectors.deselect_images and any(
        c.name == selectors.deselect_images and c.role == "button"
        for c in view.controls
    ):
        view = ui.click(
            selectors.deselect_images,
            lambda v: not any(
                c.name == selectors.deselect_images and c.role == "button"
                for c in v.controls
            ),
        )
    if not any(c.name == selectors.mode and c.role == "button" for c in view.controls):
        if not (selectors.tools_button and selectors.create_video_item):
            raise UIError("Videos mode is not active and cannot be selected")
        ui.click(
            selectors.tools_button,
            lambda v: any(
                c.name == selectors.create_video_item and c.action == "click"
                for c in v.controls
            ),
        )
        view = ui.click(
            selectors.create_video_item,
            lambda v: any(
                c.name == selectors.mode and c.role == "button" for c in v.controls
            ),
        )
    return view


def _ensure_video_format(ui, selectors):
    """Lock Format -> Video (if present) and Aspect ratio -> Portrait (9:16)."""
    view = ui.snapshot()
    if selectors.format_prefix and selectors.format_video:
        target_fmt = f"{selectors.format_prefix.strip()} {selectors.format_video}"
        fmt_btns = [
            c
            for c in view.controls
            if c.role == "button" and c.name.startswith(selectors.format_prefix)
        ]
        if len(fmt_btns) == 1 and fmt_btns[0].name != target_fmt:
            ui.click(
                fmt_btns[0].name,
                lambda v: any(
                    c.name == selectors.format_video
                    and c.role in {"menu item", "menuitem", "menu item radio button"}
                    for c in v.controls
                ),
            )
            view = ui.click(
                selectors.format_video,
                lambda v: any(
                    c.name == target_fmt and c.role == "button" for c in v.controls
                ),
            )
    if selectors.aspect_ratio_prefix and selectors.aspect_ratio_portrait:
        target_ar = f"{selectors.aspect_ratio_prefix.strip()} {selectors.aspect_ratio_portrait}"
        ar_btns = [
            c
            for c in view.controls
            if c.role == "button" and c.name.startswith(selectors.aspect_ratio_prefix)
        ]
        if len(ar_btns) != 1:
            raise UIError("Cannot locate video aspect ratio control")
        if ar_btns[0].name != target_ar:
            ui.click(
                ar_btns[0].name,
                lambda v: any(
                    c.name == selectors.aspect_ratio_portrait
                    and c.role in {"menu item", "menuitem", "menu item radio button"}
                    for c in v.controls
                ),
            )
            view = ui.click(
                selectors.aspect_ratio_portrait,
                lambda v: any(
                    c.name == target_ar and c.role == "button" for c in v.controls
                ),
            )
    return view


def confirm_blob_save_dialog(gemini_hwnd, downloads, before, *, timeout=15):
    """Confirm ONLY Gemini's native MP4 Save As dialog (blob:...), never arbitrary dialogs."""
    try:
        import ctypes
        from ctypes import wintypes
        import time
    except ImportError:
        return False
    user32 = ctypes.windll.user32
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(gemini_hwnd, ctypes.byref(pid))
    gemini_pid = pid.value

    def _window_text(hwnd):
        length = user32.SendMessageW(hwnd, 0x000E, 0, 0)  # WM_GETTEXTLENGTH
        if length <= 0:
            length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(max(1, length) + 1)
        if not user32.SendMessageW(hwnd, 0x000D, len(buf), buf):  # WM_GETTEXT
            user32.GetWindowTextW(hwnd, buf, len(buf))
        return buf.value

    def _class_name(hwnd):
        buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, buf, 256)
        return buf.value

    def _find_dialog():
        found = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        def visit(hwnd, _):
            if not user32.IsWindowVisible(hwnd) or _class_name(hwnd) != "#32770":
                return True
            dpid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(dpid))
            if dpid.value != gemini_pid:
                return True
            title = _window_text(hwnd)
            if title.lower().startswith("blob:") or "save as" in title.lower():
                found.append(hwnd)
            return True

        user32.EnumWindows(visit, 0)
        return found[0] if found else None

    def _find_save_btn_and_name(dlg):
        save_btns = []
        names = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        def visit(child, _):
            cls = _class_name(child)
            txt = _window_text(child)
            if cls == "Button" and txt.replace("&", "").strip().lower() == "save":
                save_btns.append(child)
            elif cls == "Edit" and txt:
                names.append(txt.strip())
            return True

        user32.EnumChildWindows(dlg, visit, 0)
        return (save_btns[0] if save_btns else None), names

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if new_downloads(downloads, before) is not None:
            return False
        dlg = _find_dialog()
        if dlg:
            btn, names = _find_save_btn_and_name(dlg)
            safe_name = any(
                re.fullmatch(r"[A-Za-z0-9._-]+(?:\.mp4)?", n)
                and ".." not in n
                and ("video" in n.lower() or n.lower().endswith(".mp4"))
                for n in names
            )
            if not safe_name:
                raise UIError("Unexpected filename in video Save As dialog")
            if btn is not None:
                user32.PostMessageW(btn, 0x00F5, 0, 0)  # BM_CLICK
            else:
                user32.PostMessageW(dlg, 0x0111, 1, 0)  # WM_COMMAND IDOK
            return True
        time.sleep(0.25)
    return False


def generate_scene(ctx, selectors, task, target, before_submit):
    """Each call owns a fresh stateless Gemini Videos session for one scene."""
    downloads = Path.home() / "Downloads"
    download_baseline(downloads)

    def check_health(view, *, can_retry=False, baseline_errors=0):
        if any(QUOTA.search(item) for item in view.text):
            raise OmniQuota("Omni daily quota reached")
        if not can_retry and _transient_count(view, selectors.retryable) > baseline_errors:
            raise UIError("Omni reported a service error")
        return True

    def format_ok(view):
        if selectors.format_prefix and selectors.format_video:
            fmt_btns = [
                c
                for c in view.controls
                if c.role == "button" and c.name.startswith(selectors.format_prefix)
            ]
            if fmt_btns and fmt_btns[0].name != f"{selectors.format_prefix.strip()} {selectors.format_video}":
                return False
        if selectors.aspect_ratio_prefix and selectors.aspect_ratio_portrait:
            target_ar = f"{selectors.aspect_ratio_prefix.strip()} {selectors.aspect_ratio_portrait}"
            ar_btns = [
                c
                for c in view.controls
                if c.role == "button" and c.name.startswith(selectors.aspect_ratio_prefix)
            ]
            if len(ar_btns) != 1 or ar_btns[0].name != target_ar:
                return False
        return True

    def controls(view, *, attached=False, text=""):
        check_health(view, can_retry=True)
        if not any(c.name == selectors.mode and c.role == "button" for c in view.controls):
            return False
        if not format_ok(view):
            return False
        if _is_generating(view, selectors.generating) or _download_button(
            view, selectors.download
        ):
            return False
        field = view.find(selectors.composer, "fill")
        attach_count = sum(
            c.name == selectors.attachment and c.role == "button" for c in view.controls
        )
        expected_val = '[value:"Describe your video"]' if not text else f'[value:"{text}"]'
        val_ok = (
            f'[value:"{text}"]' in field.details
            or (not text and expected_val in field.details)
            or (not text and '[value:""]' in field.details)
        )
        return (
            field.role == "edit"
            and val_ok
            and attach_count == (1 if attached else 0)
        )

    def started(view):
        return check_health(view) and (
            _is_generating(view, selectors.generating)
            or _download_button(view, selectors.download) is not None
        )

    launch_gemini(ctx)
    with desktop(ctx, selectors.window, stage="omni") as ui:
        ui.wait(
            lambda v: check_health(v, can_retry=True)
            and any(
                c.name in {selectors.composer, selectors.new_scene}
                for c in v.controls
            ),
            timeout=30,
        )
        _ensure_videos_mode(ui, selectors, check_health)
        view = _ensure_video_format(ui, selectors)
        baseline_errors = _transient_count(view, selectors.retryable)
        if not controls(view):
            raise UIError("Omni composer is unavailable or not empty")
        focused = ui._act("Click", label=view.find(selectors.composer, "fill").label)
        if not controls(focused):
            raise UIError("Omni composer changed before keyframe paste")
        ctx.check()
        offer_keyframe(ui.handle, task.keyframe)
        if not controls(ui.snapshot()):
            raise UIError("Omni composer changed before keyframe paste")
        pasted = ui._act("Shortcut", shortcut="ctrl+v")
        if not controls(pasted, attached=True):
            ui.wait(lambda v: controls(v, attached=True), timeout=20)
        ui.type(
            selectors.composer,
            task.motion_prompt,
            require=lambda v: controls(v, attached=True),
        )

        def submit_precondition(v):
            if not controls(v, attached=True, text=task.motion_prompt):
                return False
            v.find(selectors.generate)
            before_submit()
            return True

        ui.click(selectors.generate, started, require=submit_precondition)

        def ready(v):
            check_health(v, baseline_errors=baseline_errors)
            return (
                not _is_generating(v, selectors.generating)
                and _download_button(v, selectors.download) is not None
            )

        ready_view = ui.wait(ready, timeout=240)
        dl = _download_button(ready_view, selectors.download)
        if dl is None:
            raise UIError("Omni download button missing")
        before = download_baseline(downloads)
        # Bypass post-click Snapshot on this single download click so Gemini's
        # native blob: MP4 Save As dialog does not trip the global BLOCKED guard.
        answer = ui.call("Click", label=dl.label)
        if not re.fullmatch(r"Single left clicked at \(-?\d+,-?\d+\)\.", answer):
            raise UIError("Unconfirmed desktop click")
        confirm_blob_save_dialog(ui.handle, downloads, before, timeout=20)
        wait_end = None
        import time as _t
        wait_end = _t.monotonic() + 60
        source = None
        while _t.monotonic() < wait_end:
            ctx.check()
            source = new_downloads(downloads, before)
            if source is not None:
                break
            _t.sleep(min(0.5, ctx.remaining()))
        if source is None:
            raise UIError("Omni download disappeared")
        check_health(ui.snapshot(), baseline_errors=baseline_errors)
        collect_download(ctx, source, target)


def sync_clip(ctx, raw, output, narration_duration):
    try:
        duration = wan.probe(ctx, raw, "video")
        if not MIN_RAW_SECONDS <= duration <= MAX_RAW_SECONDS:
            raise UIError("Unexpected Omni video duration")
        frames = max(2, round(narration_duration * 24))
        scale = narration_duration / duration
        ctx.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-i",
                raw,
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                f"setpts={scale:.9f}*(PTS-STARTPTS),fps=24,tpad=stop_mode=clone:stop_duration=0.15",
                "-frames:v",
                str(frames),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                output,
            ],
            timeout=60,
        )
        if abs(wan.probe(ctx, output, "video") - narration_duration) > 1 / 24:
            raise UIError("Omni clip does not match narration")
    except Cutoff:
        raise
    except (CommandFailed, TimeoutError, ValueError, KeyError, TypeError):
        raise UIError("Omni clip validation or conversion failed") from None


def render_scene(ctx, selectors, task, clip, scene, receipt, persist):
    def before_submit():
        receipt.submitted = True
        persist()

    with tempfile.TemporaryDirectory(
        dir=clip.parent, ignore_cleanup_errors=True
    ) as temporary:
        work = Path(temporary)
        raw, synced = work / "download.mp4", work / "scene.mp4"
        generate_scene(ctx, selectors, task, raw, before_submit)
        sync_clip(ctx, raw, synced, scene.duration_sec)
        ctx.check()
        synced.replace(clip)
        receipt.clip_sha256 = wan.digest(clip)
        persist()
        scene.clip_path = f"clips/{clip.name}"


def video(ctx, ep, *, allow_wan_fallback=False):
    """Produce original-format clips with Gemini Videos (Omni).

    Wan 2.2 fallback is disabled by default so 'In This Town' stays Omni-only;
    completed Omni receipts are preserved in omni_state.json for clean resume.
    """
    ctx.check()
    clips = wan.media_folder(ctx, "clips")
    path = ctx.folder / "omni_state.json"
    try:
        state = (
            read_record(path, OmniState)
            if path.exists() or path.is_symlink()
            else OmniState()
        )
    except UIError:
        ctx.check()
        if not allow_wan_fallback:
            raise UIError("Omni checkpoint unavailable (Wan fallback disabled)") from None
        ctx.report("Omni checkpoint unavailable. Rendering clips with Wan 2.2.")
        wan.video(ctx, ep)
        return

    def persist():
        ctx.check()
        save(path, state.model_dump(mode="json"))

    if not state.fallback:
        try:
            selectors = read_record(ctx.root / "config/omni_ui.json", Selectors)
        except UIError:
            state.fallback = "unavailable"

    unfinished = []
    attempted_omni = False
    try:
        for scene in ep.scenes:
            ctx.check()
            task = scene_task(ctx, scene)
            fingerprint = hashlib.sha256(
                json.dumps(
                    [wan.digest(task.keyframe), task.motion_prompt, scene.duration_sec]
                ).encode()
            ).hexdigest()
            key = f"{scene.idx:03d}"
            clip = clips / f"s{key}.mp4"
            receipt = state.scenes.get(key)
            if receipt and receipt.input_sha256 == fingerprint:
                if (
                    receipt.clip_sha256
                    and clip.is_file()
                    and not clip.is_symlink()
                    and wan.digest(clip) == receipt.clip_sha256
                ):
                    scene.clip_path = f"clips/{clip.name}"
                    continue
                if not state.fallback and (
                    receipt.submitted or receipt.attempts >= MAX_ATTEMPTS
                ):
                    state.fallback = "interrupted"
            else:
                receipt = None

            if state.fallback:
                unfinished.append(scene)
                continue

            attempted_omni = True
            attempts = receipt.attempts if receipt else 0
            for attempt in range(attempts + 1, MAX_ATTEMPTS + 1):
                receipt = Receipt(input_sha256=fingerprint, attempts=attempt)
                state.scenes[key] = receipt
                persist()
                try:
                    render_scene(ctx, selectors, task, clip, scene, receipt, persist)
                except OmniRetryable:
                    if not receipt.submitted and attempt < MAX_ATTEMPTS:
                        continue
                    state.fallback = "failed"
                except OmniQuota:
                    state.fallback = "quota"
                except UIError:
                    state.fallback = "failed"
                break
            if state.fallback:
                unfinished.append(scene)
    finally:
        if attempted_omni:
            close_gemini()

    if unfinished:
        persist()
        if not allow_wan_fallback:
            ctx.report(
                f"Omni stopped ({state.fallback}). Remaining scenes preserved for Omni resume (Wan 2.2 disabled)."
            )
            raise UIError(
                f"Omni stopped ({state.fallback}) with {len(unfinished)} scene(s) remaining"
            )
        ctx.report(
            f"Omni {state.fallback}. Rendering the remaining clips with Wan 2.2."
        )
        wan.video(ctx, ep.model_copy(update={"scenes": unfinished}))
