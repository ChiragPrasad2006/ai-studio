"""Register a pinned job over the loopback API, paused until explicitly enabled."""

import argparse
import hashlib
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parents[1]
NAME = "Studio nightly short"


def pin(root):
    digest = hashlib.sha256()
    for folder, pattern in (
        ("scripts", "episode_gate.py"),
        ("pipeline", "*.py"),
        ("workers", "*.py"),
        ("workflows", "*.json"),
        ("skills/viral-editing-playbook", "SKILL.md"),
        ("skills/omni-video-cookbook", "SKILL.md"),
    ):
        for path in sorted((root / folder).rglob(pattern)):
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Studio source escaped workspace")
            relative = path.relative_to(root).as_posix()
            digest.update(
                relative.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
            )
    return "studio-nightly-v1:" + digest.hexdigest()


def register(client, enable=False, root=ROOT):
    project = (
        client.post("/api/projects", json={"root": str(root), "name": "ai-studio"})
        .raise_for_status()
        .json()
    )
    jobs = "/api/automations/jobs"
    existing = [
        row
        for row in client.get(jobs).raise_for_status().json()["jobs"]
        if row["name"] == NAME and row["project_id"] == project["id"]
    ]
    if len(existing) > 1:
        raise ValueError("Resolve duplicate studio jobs before registering")
    payload = dict(
        name=NAME,
        project_id=project["id"],
        prompt=pin(root),
        profile_id="qwen35_35b_a3b_think_32k",
        no_agent=True,
        trigger_type="cron",
        trigger_config={"cron": "30 20 * * *"},
        no_agent_gate_script="scripts/episode_gate.py",
        expected_interval_minutes=1500,
        timeout_minutes=300,
        allow_memory=False,
        max_retries=0,
        harness_task_id="",
        permissions=dict(
            read_files=True,
            write_files=True,
            execute_commands=True,
            desktop_control=True,
            use_worktree=False,
        ),
    )
    if existing:
        uri = jobs + "/" + existing[0]["id"]
        if existing[0]["status"] != "paused":
            client.post(uri + "/pause").raise_for_status()
        job = client.patch(uri, json=payload).raise_for_status().json()
    else:
        job = (
            client.post(jobs, json={**payload, "status": "paused"})
            .raise_for_status()
            .json()
        )
    if (
        job["status"] != "paused"
        or job["gate_sha256"]
        != hashlib.sha256((root / "scripts/episode_gate.py").read_bytes()).hexdigest()
    ):
        raise RuntimeError("Job was not safely pinned and paused")
    if enable:
        health = client.get("/api/studio/status").raise_for_status().json()
        if health["stopped"] or not health["discord"]:
            raise RuntimeError("Check emergency stop and Discord before enabling")
        job = client.post(jobs + "/" + job["id"] + "/resume").raise_for_status().json()
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--enable", action="store_true")
    with httpx.Client(
        base_url="http://127.0.0.1:8000", trust_env=False, timeout=60
    ) as client:
        job = register(client, parser.parse_args().enable)
        print(
            job["id"], job["status"], job["trigger_config"], "UTC", job["gate_sha256"]
        )
