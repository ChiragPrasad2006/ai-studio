"""Post-approval upload forms. The operator attaches the approved file in-app."""

from hashlib import file_digest
from hmac import compare_digest

from pipeline.supervised_ui import UIError, desktop


class PublisherAdapter:
    def __init__(self, ctx, *, expected_sha256):
        self.ctx = ctx
        self.expected_sha256 = expected_sha256

    def publish(self, platform, video, metadata, *, before_click=None):
        self.ctx.check()
        if platform not in {"youtube", "instagram"}:
            raise UIError("Unknown publishing platform")
        if not video.is_file() or video.is_symlink() or video.suffix.lower() != ".mp4":
            raise UIError("Expected approved MP4")

        def verify_file():
            self.ctx.check()
            with video.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            if not compare_digest(digest, self.expected_sha256):
                raise UIError("Approved media digest mismatch")

        def attached(view):
            names = [name for name in view.text if name.lower().endswith(".mp4")]
            return names == [video.name]

        verify_file()
        window = "YouTube Studio" if platform == "youtube" else "Instagram"
        tags = " ".join("#" + tag.lstrip("#") for tag in metadata.hashtags)
        description = " ".join((metadata.description + " " + tags).split())
        with desktop(self.ctx, window) as ui:
            if not attached(ui.snapshot()):
                raise UIError(
                    "Attach the approved MP4 in the upload window after approval"
                )
            if platform == "youtube":
                fields = {"Title": metadata.title, "Description": description}
                button, confirmation = "Publish", "Video published"
                if "Public" not in ui.snapshot().text:
                    raise UIError("Open the public visibility step in YouTube Studio")
            else:
                fields = {"Write a caption": f"{metadata.title} {description}".strip()}
                button, confirmation = "Share", "Your reel has been shared"
            for name, value in fields.items():
                ui.type(name, value, require=attached)

            def ready(view):
                if not attached(view) or confirmation in view.text:
                    return False
                if platform == "youtube" and not any(
                    c.name == "Public"
                    and ("[selected]" in c.details or "[toggle:On]" in c.details)
                    for c in view.controls
                ):
                    return False
                return all(
                    f'[value:"{value}"]' in view.find(name, "fill").details
                    for name, value in fields.items()
                )

            verify_file()
            if before_click:
                before_click()
            ui.click(button, lambda view: confirmation in view.text, require=ready)
