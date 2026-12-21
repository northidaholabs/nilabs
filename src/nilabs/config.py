"""Configuration and human-controlled security policy for NILabs CLI & MCP."""

from __future__ import annotations

import json
import os
import secrets
import urllib.parse
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_LOCAL_URL = "http://127.0.0.1:8787/api/corridor"
DEFAULT_CLOUD_URL = "https://northidaholabs.com/api/corridor"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def is_loopback_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in LOOPBACK_HOSTS


def default_config_path() -> Path:
    env_path = os.environ.get("NILABS_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "nilabs" / "config.json"


@dataclass
class NilabsConfig:
    local_url: str = DEFAULT_LOCAL_URL
    local_token: str | None = None
    cloud_url: str = DEFAULT_CLOUD_URL
    cloud_token: str | None = None
    # Human-controlled opt-in for cloud MCP calls (speed bump against prompt injection;
    # agents with direct filesystem write access are outside this boundary).
    allow_cloud_mcp: bool = False

    def resolved_local_url(self) -> str:
        return (os.environ.get("NILABS_LOCAL_URL") or self.local_url or DEFAULT_LOCAL_URL).strip().rstrip("/")

    def resolved_local_token(self) -> str | None:
        tok = (os.environ.get("NILABS_LOCAL_TOKEN") or os.environ.get("NILABS_TOKEN") or self.local_token or "").strip()
        return tok or None

    def resolved_cloud_url(self) -> str:
        return (os.environ.get("NILABS_CLOUD_URL") or self.cloud_url or DEFAULT_CLOUD_URL).strip().rstrip("/")

    def resolved_cloud_token(self) -> str | None:
        tok = (os.environ.get("NILABS_CLOUD_TOKEN") or self.cloud_token or "").strip()
        return tok or None


def load_config(path: Path | None = None) -> NilabsConfig:
    cfg_path = path or default_config_path()
    if not cfg_path.is_file():
        return NilabsConfig()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return NilabsConfig()
    return NilabsConfig(
        local_url=str(raw.get("local_url") or DEFAULT_LOCAL_URL),
        local_token=str(raw["local_token"]) if isinstance(raw.get("local_token"), str) and raw["local_token"] else None,
        cloud_url=str(raw.get("cloud_url") or DEFAULT_CLOUD_URL),
        cloud_token=str(raw["cloud_token"]) if isinstance(raw.get("cloud_token"), str) and raw["cloud_token"] else None,
        allow_cloud_mcp=raw.get("allow_cloud_mcp") is True,
    )


def save_config(cfg: NilabsConfig, path: Path | None = None) -> Path:
    cfg_path = path or default_config_path()
    created_dir = not cfg_path.parent.exists()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    if created_dir:
        try:
            os.chmod(cfg_path.parent, 0o700)
        except OSError:
            pass
    payload = (json.dumps(asdict(cfg), indent=2) + "\n").encode("utf-8")
    tmp = cfg_path.parent / f".{cfg_path.name}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        tmp.replace(cfg_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return cfg_path
