"""Read-only, isolated probe. Scheduler runs a pinned copy with the workspace as cwd."""

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))


def gate(root, today=None):
    today = today or datetime.now(IST).date().isoformat()
    if shutil.disk_usage(root).free < 10 * 1024**3:
        return "NO_ISSUES"
    candidates = []
    for path in sorted((root / "episodes").glob("*/episode.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("dry_run"):
            continue
        if data["episode_id"] != path.parent.name:
            raise ValueError("Invalid episode directory")
        stage = data["stage"]
        if stage in {"AWAIT_APPROVAL", "AWAIT_ASSET_CLEANUP"} or (
            stage == "PUBLISHED" and data["created_at_ist"][:10] == today
        ):
            return "NO_ISSUES"
        if stage not in {"PUBLISHED", "REJECTED"}:
            candidates.append((data["created_at_ist"], data["episode_id"]))
    episode = min(candidates)[1] if candidates else "short-" + today
    if not candidates and (root / "episodes" / episode / "episode.json").exists():
        return "NO_ISSUES"
    return json.dumps(
        {"action": "start_or_resume", "episode_id": episode}, separators=(",", ":")
    )


if __name__ == "__main__":
    print(gate(Path.cwd()))
