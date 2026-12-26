"""Self-diagnostic checks (`nilabs doctor`) for humans and autonomous agents."""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from nilabs import __version__
from nilabs.client import CURRENT_CORRIDOR_MODEL, VALID_ENGINES, NilabsClient, NilabsError
from nilabs.config import load_config
from nilabs.local_install import verify_local_weights
from nilabs.onnx_support import onnx_status

AGENT_SKILL_TARGETS: dict[str, Path] = {
    "claude": Path(".claude/skills/nilabs/SKILL.md"),
    "cursor": Path(".cursor/skills/nilabs/SKILL.md"),
    "antigravity": Path(".gemini/skills/nilabs/SKILL.md"),
    "agents": Path(".agents/skills/nilabs/SKILL.md"),
}


def read_local_entitlement(account: dict[str, Any] | None) -> tuple[bool | None, str | None]:
    """Pull `local_entitled` / `local_expires_at` off a `/api/corridor/me` payload."""
    if not isinstance(account, dict):
        return None, None
    entitled = account.get("local_entitled")
    expires = account.get("local_expires_at")
    entitled_out = entitled if isinstance(entitled, bool) else None
    expires_out = expires if isinstance(expires, str) and expires.strip() else None
    return entitled_out, expires_out


def run_doctor(
    cfg_path: Path,
    *,
    home: Path | None = None,
    check_local: bool = True,
    check_cloud: bool = True,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Inspect local runtime, engine reachability, cloud auth, entitlement, and local weights."""
    cfg = load_config(cfg_path)
    user_home = home or Path.home()
    weights_dir = models_dir if models_dir is not None else user_home / ".nilabs" / "models"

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
        "local_entitled": None,
        "local_expires_at": None,
    }
    if check_cloud and cloud_tok:
        client = NilabsClient(cfg.resolved_cloud_url(), execution="cloud", token=cloud_tok, timeout_s=8.0)
        try:
            account = client.me()
            cloud_info["account"] = account
            cloud_info["authenticated"] = True
            entitled, expires = read_local_entitlement(account)
            cloud_info["local_entitled"] = entitled
            cloud_info["local_expires_at"] = expires
        except NilabsError as exc:
            cloud_info["error"] = str(exc)

    try:
        weights = verify_local_weights(weights_dir)
    except OSError as exc:
        weights = {
            "dest": str(weights_dir),
            "verified": False,
            "status": "missing",
            "detail": str(exc),
            "artifacts": [],
        }
    onnx = onnx_status(weights_dir)

    ready_local = bool(local_info["reachable"])
    ready_cloud = bool(cloud_info["authenticated"])
    next_steps: list[str] = []
    if not ready_local and not ready_cloud:
        next_steps.append("For 3 free hosted cloud runs: nilabs auth --email you@company.com --create-key")
        next_steps.append(
            "For air-gapped local runs: nilabs install-local, then start the nil-corridor container "
            "and run nilabs config set-local http://127.0.0.1:8787/api/corridor"
        )
    if cloud_info.get("local_entitled") is True and not weights.get("verified"):
        next_steps.append("Local entitlement is active but weights are not verified. Run: nilabs install-local")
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
        "local_entitled": cloud_info.get("local_entitled"),
        "local_expires_at": cloud_info.get("local_expires_at"),
        "local_weights": weights,
        "engines": list(VALID_ENGINES),
        "current_corridor_model": CURRENT_CORRIDOR_MODEL,
        "onnx": onnx,
        "tools": tools,
        "agent_skills_installed": skills_installed,
        "local": local_info,
        "cloud": cloud_info,
        "next_steps": next_steps,
    }
