"""Self-diagnostic checks (`nilabs doctor`) for humans and autonomous agents."""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from nilabs import __version__
from nilabs.client import NilabsClient, NilabsError
from nilabs.config import load_config

AGENT_SKILL_TARGETS: dict[str, Path] = {
    "claude": Path(".claude/skills/nilabs/SKILL.md"),
    "cursor": Path(".cursor/skills/nilabs/SKILL.md"),
    "antigravity": Path(".gemini/skills/nilabs/SKILL.md"),
    "agents": Path(".agents/skills/nilabs/SKILL.md"),
}


def run_doctor(
    cfg_path: Path,
    *,
    home: Path | None = None,
    check_local: bool = True,
    check_cloud: bool = True,
) -> dict[str, Any]:
    """Inspect local runtime, engine reachability, cloud auth, and installed agent skills."""
    cfg = load_config(cfg_path)
    user_home = home or Path.home()

    tools = {name: shutil.which(name) for name in ("nilabs", "uv", "pipx", "docker", "podman")}
    skills_installed = {
        agent: (user_home / rel).is_file() for agent, rel in AGENT_SKILL_TARGETS.items()
    }

    local_info: dict[str, Any] = {"checked": check_local, "url": cfg.resolved_local_url(), "reachable": False}
    if check_local:
        client = NilabsClient(
            cfg.resolved_local_url(),
            execution="local",
            token=cfg.resolved_local_token(),
            timeout_s=3.0,
        )
        try:
            local_info["health"] = client.health()
            local_info["reachable"] = True
        except NilabsError as exc:
            local_info["error"] = str(exc)

    cloud_tok = cfg.resolved_cloud_token()
    cloud_info: dict[str, Any] = {
        "checked": check_cloud,
        "url": cfg.resolved_cloud_url(),
        "token_configured": bool(cloud_tok),
        "authenticated": False,
    }
    if check_cloud and cloud_tok:
        client = NilabsClient(cfg.resolved_cloud_url(), execution="cloud", token=cloud_tok, timeout_s=8.0)
        try:
            cloud_info["account"] = client.me()
            cloud_info["authenticated"] = True
        except NilabsError as exc:
            cloud_info["error"] = str(exc)

    ready_local = bool(local_info["reachable"])
    ready_cloud = bool(cloud_info["authenticated"])
    next_steps: list[str] = []
    if not ready_local and not ready_cloud:
        next_steps.append("For 3 free hosted cloud runs: nilabs auth --email you@company.com --create-key")
        next_steps.append("For air-gapped local runs: start nil-corridor container on 127.0.0.1:8787 and run nilabs config set-local http://127.0.0.1:8787/api/corridor --token <token>")
    if not any(skills_installed.values()):
        next_steps.append("For AI agents (Claude/Cursor/Antigravity): nilabs install-agent all --apply")

    return {
        "ok": True,
        "ready": ready_local or ready_cloud,
        "nilabs_version": __version__,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "config_path": str(cfg_path),
        "allow_cloud_mcp": cfg.allow_cloud_mcp,
        "tools": tools,
        "agent_skills_installed": skills_installed,
        "local": local_info,
        "cloud": cloud_info,
        "next_steps": next_steps,
    }
