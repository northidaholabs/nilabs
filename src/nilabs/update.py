"""Opt-in update checks, one-command updates, rollback, and renewal reminders.

Air-gap rule: nothing in this module touches the network unless the buyer ran
`nilabs update` (with or without `--check`) or opted in to the daily check,
which runs `nilabs update --check`. Reading the saved status file, rolling
back, and managing the schedule are local-only.

The daily check is off until the buyer says yes. `install-local` offers it
once, default No.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nilabs.client import NilabsAPIError, NilabsClient, NilabsError
from nilabs.config import default_config_path
from nilabs.local_install import (
    CONTAINER_IMAGE,
    MODEL_LINK_NAME,
    destination_root,
    install_local_weights,
    validate_install_component,
)

STATUS_SCHEMA = "nilabs-update-status/v1"
STATUS_FILENAME = "update-status.json"
PREVIOUS_FILENAME = "previous.json"
SCHEDULE_BASENAME = "nilabs-update-check"
LAUNCHD_LABEL = "com.northidaholabs.nilabs-update-check"
WINDOWS_TASK_NAME = "NILabs update check"
RENEWAL_NOTICE_DAYS = 30
RENEWAL_URGENT_DAYS = 7
CONTAINER_REPO = "northidaholabs/nil-corridor"
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def nilabs_config_dir() -> Path:
    """Directory that holds config.json, nilabs.lic, and update-status.json."""
    return default_config_path().expanduser().parent


def update_status_path() -> Path:
    return nilabs_config_dir() / STATUS_FILENAME


def _atomic_write_json(path: Path, doc: dict[str, Any], *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def read_update_status(path: Path | None = None) -> dict[str, Any] | None:
    target = path or update_status_path()
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        doc = json.loads(raw)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def write_update_status(doc: dict[str, Any], path: Path | None = None) -> Path:
    target = path or update_status_path()
    _atomic_write_json(target, doc)
    return target


# ---------------------------------------------------------------- versions


def _version_key(version: str) -> tuple[Any, ...] | None:
    text = version.strip()
    if text[:1] in ("v", "V"):
        text = text[1:]
    parts = re.split(r"[.\-_]", text)
    nums: list[int] = []
    for part in parts:
        if not part.isdigit():
            return None
        nums.append(int(part))
    return tuple(nums) if nums else None


def is_newer(available: str | None, current: str | None) -> bool:
    """True when `available` is a different, newer release than `current`."""
    if not available:
        return False
    if not current:
        return True
    if available == current:
        return False
    ka, kc = _version_key(available), _version_key(current)
    if ka is not None and kc is not None:
        width = max(len(ka), len(kc))
        ka = ka + (0,) * (width - len(ka))
        kc = kc + (0,) * (width - len(kc))
        return ka > kc
    # Unordered labels: any difference from the installed release counts as new.
    return True


def _read_json_file(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def installed_manifest(dest: Path) -> dict[str, Any] | None:
    return _read_json_file(destination_root(dest) / "latest.json")


def manifest_version(doc: dict[str, Any] | None, engine: str) -> str | None:
    if not doc or not isinstance(doc.get("artifacts"), list):
        return None
    arts = [a for a in doc["artifacts"] if isinstance(a, dict) and isinstance(a.get("version"), str)]
    if not arts:
        return None
    wanted = _preferred_kinds(engine)
    for kind in wanted:
        for art in arts:
            if art.get("kind") == kind:
                return str(art["version"])
    pointer = doc.get("model_pointer")
    if isinstance(pointer, str) and "/" in pointer:
        return pointer.split("/", 1)[0]
    return str(arts[0]["version"])


def _preferred_kinds(engine: str) -> tuple[str, ...]:
    if engine in ("nilm", "corridor_nilm"):
        return ("nilm_bundle",)
    return ("model", "nilm_bundle")


def bundle_version(bundle: dict[str, Any], engine: str) -> str | None:
    arts = bundle.get("artifacts")
    if not isinstance(arts, list):
        return None
    items = [a for a in arts if isinstance(a, dict) and isinstance(a.get("version"), str)]
    for kind in _preferred_kinds(engine):
        for art in items:
            if art.get("kind") == kind:
                return str(art["version"])
    return str(items[0]["version"]) if items else None


def infer_engine(dest: Path, requested: str | None) -> str:
    if requested:
        return requested
    doc = installed_manifest(dest)
    if doc and isinstance(doc.get("artifacts"), list):
        for art in doc["artifacts"]:
            if isinstance(art, dict) and art.get("kind") == "nilm_bundle":
                return "nilm"
    return "all"


# ---------------------------------------------------------------- container


def find_container_runtime() -> str | None:
    for name in ("docker", "podman"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _run(runner: Runner | None, argv: list[str], timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
    run = runner or subprocess.run
    return run(argv, capture_output=True, text=True, timeout=timeout, check=False)


def local_container_digest(runtime: str, runner: Runner | None = None) -> str | None:
    """Repo digest of the local engine image, or None when the image is not present."""
    proc = _run(runner, [runtime, "image", "inspect", "--format", "{{json .RepoDigests}}", CONTAINER_IMAGE], 60.0)
    if proc.returncode != 0:
        return None
    try:
        digests = json.loads(proc.stdout or "null")
    except ValueError:
        digests = None
    if isinstance(digests, list):
        for item in digests:
            if isinstance(item, str) and "@" in item:
                digest = item.split("@", 1)[1].strip()
                if _DIGEST_RE.fullmatch(digest):
                    return digest
    return "present"


def remote_container_digest(timeout: float = 15.0) -> str | None:
    """Digest of `northidaholabs/nil-corridor:latest` on Docker Hub. Reads the manifest only."""
    try:
        token_url = (
            "https://auth.docker.io/token?service=registry.docker.io&scope=repository:"
            f"{CONTAINER_REPO}:pull"
        )
        with urllib.request.urlopen(token_url, timeout=timeout) as resp:
            token = json.loads(resp.read().decode("utf-8")).get("token")
        req = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{CONTAINER_REPO}/manifests/latest",
            method="HEAD",
            headers={
                "Accept": ", ".join(
                    (
                        "application/vnd.oci.image.index.v1+json",
                        "application/vnd.docker.distribution.manifest.list.v2+json",
                        "application/vnd.oci.image.manifest.v1+json",
                        "application/vnd.docker.distribution.manifest.v2+json",
                    )
                ),
                **({"Authorization": f"Bearer {token}"} if isinstance(token, str) else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            digest = (resp.headers.get("Docker-Content-Digest") or "").strip()
        return digest if _DIGEST_RE.fullmatch(digest) else None
    except (urllib.error.URLError, OSError, ValueError, http_error_types()):
        return None


def http_error_types() -> tuple[type[BaseException], ...]:
    import http.client

    return (http.client.HTTPException,)


def container_status(
    *,
    runner: Runner | None = None,
    remote_digest: Callable[[], str | None] | None = None,
    runtime: str | None = None,
) -> dict[str, Any]:
    rt = runtime if runtime is not None else find_container_runtime()
    info: dict[str, Any] = {
        "image": CONTAINER_IMAGE,
        "runtime": Path(rt).name if rt else None,
        "in_use": False,
        "current_digest": None,
        "available_digest": None,
        "update_available": False,
    }
    if not rt:
        return info
    local = local_container_digest(rt, runner)
    if local is None:
        return info
    info["in_use"] = True
    info["current_digest"] = local
    remote = (remote_digest or remote_container_digest)()
    info["available_digest"] = remote
    if remote and local != "present":
        info["update_available"] = remote != local
    return info


def pull_container(
    runtime: str,
    runner: Runner | None = None,
    remote_digest: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Pull the engine image. Keeps the old image id so a bad pull can be retagged back."""
    before = _run(runner, [runtime, "image", "inspect", "--format", "{{.Id}}", CONTAINER_IMAGE], 60.0)
    old_id = before.stdout.strip() if before.returncode == 0 else ""
    old_digest = local_container_digest(runtime, runner)
    proc = _run(runner, [runtime, "pull", CONTAINER_IMAGE], 3600.0)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise NilabsError(f"container pull failed: {detail[-1] if detail else 'unknown error'}")
    new_digest = local_container_digest(runtime, runner)
    remote = (remote_digest or remote_container_digest)()
    if remote and new_digest and new_digest != "present" and new_digest != remote:
        if old_id:
            _run(runner, [runtime, "tag", old_id, CONTAINER_IMAGE], 60.0)
        raise NilabsError("container digest mismatch after pull; kept the previous image")
    return {
        "pulled": True,
        "previous_id": old_id or None,
        "previous_digest": old_digest,
        "digest": new_digest,
        "changed": bool(old_digest and new_digest and old_digest != new_digest),
    }


# ---------------------------------------------------------------- check


def _bundle_engine(engine: str) -> str:
    return engine.strip().lower()


def check_for_updates(
    client: NilabsClient,
    dest: Path,
    *,
    engine: str,
    status_path: Path | None = None,
    runner: Runner | None = None,
    remote_digest: Callable[[], str | None] | None = None,
    runtime: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Ask the server which bundle this license gets and compare with what is installed.

    Downloads no weights. Writes update-status.json atomically.
    """
    checked_at = _iso(now or _utc_now())
    current = manifest_version(installed_manifest(dest), engine)
    status: dict[str, Any] = {
        "schema": STATUS_SCHEMA,
        "engine": engine,
        "current_version": current,
        "available_version": None,
        "update_available": False,
        "local_entitled": None,
        "local_expires_at": None,
        "payment_link": None,
        "checked_at": checked_at,
        "pending": False,
    }
    try:
        bundle = client.local_bundle(_bundle_engine(engine), check=True)
    except NilabsAPIError as exc:
        body = exc.body if isinstance(exc.body, dict) else {}
        if exc.status == 403 or body.get("error") == "local_not_entitled":
            status["local_entitled"] = False
            expires = body.get("local_expires_at")
            status["local_expires_at"] = expires if isinstance(expires, str) else None
            link = body.get("payment_link")
            status["payment_link"] = link if isinstance(link, str) and link.strip() else None
            status["container"] = container_status(runner=runner, remote_digest=remote_digest, runtime=runtime)
            write_update_status(status, status_path)
            return status
        raise
    pending = getattr(bundle, "http_status", 200) == 202 or (
        bundle.get("nilm_fulfillment_status") == "pending" and not bundle.get("artifacts")
    )
    status["pending"] = pending
    if pending and "local_entitled" not in bundle:
        status["local_entitled"] = True
    else:
        status["local_entitled"] = bundle.get("local_entitled") is True
    expires = bundle.get("local_expires_at")
    status["local_expires_at"] = expires if isinstance(expires, str) else None
    link = bundle.get("payment_link")
    status["payment_link"] = link.strip() if isinstance(link, str) and link.strip() else None
    available = None if pending else bundle_version(bundle, engine)
    status["available_version"] = available
    status["update_available"] = is_newer(available, current)
    status["container"] = container_status(runner=runner, remote_digest=remote_digest, runtime=runtime)
    write_update_status(status, status_path)
    return status


# ---------------------------------------------------------------- apply and rollback


def _save_previous(root: Path) -> None:
    latest = root / "latest.json"
    if not latest.is_file():
        return
    doc = _read_json_file(latest)
    if doc is None:
        return
    pointer = root / MODEL_LINK_NAME
    if pointer.is_symlink():
        doc["rollback_pointer"] = {"type": "symlink", "target": os.readlink(pointer)}
    elif pointer.is_file():
        doc["rollback_pointer"] = {"type": "copy"}
    else:
        doc["rollback_pointer"] = None
    _atomic_write_json(root / PREVIOUS_FILENAME, doc, mode=0o644)


def apply_update(
    client: NilabsClient,
    dest: Path,
    *,
    engine: str,
    status_path: Path | None = None,
    pcc_models_dir: Path | None = None,
    license_dest: Path | None = None,
    runner: Runner | None = None,
    remote_digest: Callable[[], str | None] | None = None,
    runtime: str | None = None,
) -> dict[str, Any]:
    """Install newer weights through the verified install path, then pull the engine image."""
    status = check_for_updates(
        client,
        dest,
        engine=engine,
        status_path=status_path,
        runner=runner,
        remote_digest=remote_digest,
        runtime=runtime,
    )
    result: dict[str, Any] = {"ok": True, "status": status, "weights_updated": False, "container": None}
    if status.get("local_entitled") is False:
        result["ok"] = False
        return result
    root = destination_root(dest)
    container = status.get("container") or {}
    pulled: dict[str, Any] | None = None
    if container.get("runtime") and container.get("in_use") and container.get("update_available"):
        runtime_path = find_container_runtime() if runtime is None else runtime
        try:
            pulled = pull_container(runtime_path or str(container["runtime"]), runner, remote_digest)
            result["container"] = pulled
        except NilabsError as exc:
            # The pull failed or the digest did not match. Weights are not touched.
            result["ok"] = False
            result["container"] = {"pulled": False, "error": str(exc)}
            return result
    if status.get("update_available") and not status.get("pending"):
        _save_previous(root)
        # install_local_weights stages, SHA-256 and size checks, and only then
        # publishes. Any failure raises before latest.json or model.pt change.
        try:
            installed = install_local_weights(
                client,
                dest,
                engine=engine,
                pcc_models_dir=pcc_models_dir,
                license_dest=license_dest,
            )
        except Exception:
            if pulled and pulled.get("changed") and pulled.get("previous_id"):
                rt = find_container_runtime() if runtime is None else runtime
                if rt:
                    _run(runner, [rt, "tag", str(pulled["previous_id"]), CONTAINER_IMAGE], 60.0)
                    result["container"] = {"pulled": False, "reverted": True}
            raise
        if installed.get("pending"):
            result["pending"] = True
        else:
            result["weights_updated"] = True
            result["install"] = installed
    after = manifest_version(installed_manifest(dest), engine)
    status["current_version"] = after
    status["update_available"] = is_newer(status.get("available_version"), after)
    if result.get("container") and result["container"].get("pulled"):
        status["container"] = container_status(runner=runner, remote_digest=remote_digest, runtime=runtime)
    write_update_status(status, status_path)
    result["previous_available"] = (root / PREVIOUS_FILENAME).is_file()
    return result


def rollback_update(dest: Path, *, status_path: Path | None = None) -> dict[str, Any]:
    """Point latest.json and model.pt back at the version saved before the last update."""
    root = destination_root(dest)
    previous = _read_json_file(root / PREVIOUS_FILENAME)
    if previous is None:
        raise NilabsError("no previous version to roll back to")
    arts = previous.get("artifacts")
    if not isinstance(arts, list) or not arts:
        raise NilabsError("previous.json lists no artifacts")
    for art in arts:
        if not isinstance(art, dict):
            raise NilabsError("previous.json artifact is invalid")
        version = validate_install_component("version", art.get("version"))
        filename = validate_install_component("filename", art.get("filename"))
        target = root / version / filename
        if not target.is_file():
            raise NilabsError(f"previous version file is missing: {version}/{filename}")
    current = _read_json_file(root / "latest.json")
    pointer = root / MODEL_LINK_NAME
    current_pointer: dict[str, Any] | None
    if pointer.is_symlink():
        current_pointer = {"type": "symlink", "target": os.readlink(pointer)}
    elif pointer.is_file():
        current_pointer = {"type": "copy"}
    else:
        current_pointer = None
    pointer_info = previous.get("rollback_pointer")
    restored = {k: v for k, v in previous.items() if k != "rollback_pointer"}
    _atomic_write_json(root / "latest.json", restored, mode=0o644)
    if isinstance(pointer_info, dict) and pointer_info.get("type") == "symlink":
        target_rel = str(pointer_info.get("target"))
        tmp = root / f".{MODEL_LINK_NAME}.{secrets.token_hex(8)}.tmp"
        os.symlink(target_rel, tmp)
        os.replace(tmp, pointer)
    elif isinstance(pointer_info, dict) and pointer_info.get("type") == "copy":
        rel = previous.get("model_pointer")
        if isinstance(rel, str):
            shutil.copyfile(root / rel, pointer)
    if current is not None:
        # Allow rolling forward again.
        swap = dict(current)
        swap["rollback_pointer"] = current_pointer
        _atomic_write_json(root / PREVIOUS_FILENAME, swap, mode=0o644)
    engine = "nilm" if any(isinstance(a, dict) and a.get("kind") == "nilm_bundle" for a in arts) else "all"
    version = manifest_version(restored, engine)
    status = read_update_status(status_path)
    if status is not None:
        status["current_version"] = version
        status["update_available"] = is_newer(status.get("available_version"), version)
        write_update_status(status, status_path)
    return {
        "ok": True,
        "rolled_back_to": version,
        "from_version": manifest_version(current, engine) if current else None,
        "latest_json": str(root / "latest.json"),
    }


# ---------------------------------------------------------------- renewal reminders


def parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            dt = datetime.strptime(text, "%Y-%m-%d")
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def renewal_reminder(status: dict[str, Any] | None, now: datetime | None = None) -> str | None:
    """One line when updates end within 30 days, or have ended. None otherwise."""
    if not status:
        return None
    expires = parse_time(status.get("local_expires_at"))
    if expires is None:
        return None
    current = now or _utc_now()
    days = (expires - current).total_seconds() / 86400.0
    if days > RENEWAL_NOTICE_DAYS:
        return None
    date = expires.strftime("%Y-%m-%d")
    link = status.get("payment_link")
    suffix = f" Renew: {link}" if isinstance(link, str) and link.strip() else ""
    if days < 0:
        return f"Model updates ended on {date}.{suffix}"
    if days <= RENEWAL_URGENT_DAYS:
        return f"Model updates end on {date}, within 7 days.{suffix}"
    return f"Model updates end on {date}, within 30 days.{suffix}"


def update_status_report(path: Path | None = None, now: datetime | None = None) -> dict[str, Any]:
    """Local-only view of the saved status for the MCP tool."""
    target = path or update_status_path()
    status = read_update_status(target)
    if status is None:
        return {
            "available": False,
            "status_path": str(target),
            "message": "No update check has run. Run `nilabs update --check`.",
            "renewal_reminder": None,
        }
    return {
        "available": True,
        "status_path": str(target),
        "status": status,
        "renewal_reminder": renewal_reminder(status, now),
    }


# ---------------------------------------------------------------- schedule


def nilabs_command() -> list[str]:
    exe = shutil.which("nilabs")
    if exe:
        return [exe]
    return [sys.executable, "-m", "nilabs.cli"]


def schedule_dir() -> Path:
    return nilabs_config_dir() / "schedule"


def _platform(platform: str | None) -> str:
    p = platform or sys.platform
    if p.startswith("linux") or p.startswith("freebsd"):
        return "linux"
    if p == "darwin":
        return "darwin"
    if p.startswith("win") or p == "cygwin":
        return "windows"
    return p


def render_schedule_files(platform: str | None = None, command: list[str] | None = None) -> dict[str, str]:
    """Return {filename: contents} for the daily `nilabs update --check` schedule."""
    plat = _platform(platform)
    cmd = command or nilabs_command()
    if plat == "linux":
        exec_line = " ".join(shlex.quote(c) for c in [*cmd, "update", "--check"])
        service = (
            "[Unit]\n"
            "Description=Check for NILabs model and engine updates\n\n"
            "[Service]\n"
            "Type=oneshot\n"
            f"ExecStart={exec_line}\n"
        )
        timer = (
            "[Unit]\n"
            "Description=Daily NILabs update check\n\n"
            "[Timer]\n"
            "OnCalendar=daily\n"
            "RandomizedDelaySec=1h\n"
            "Persistent=true\n\n"
            "[Install]\n"
            "WantedBy=timers.target\n"
        )
        return {f"{SCHEDULE_BASENAME}.service": service, f"{SCHEDULE_BASENAME}.timer": timer}
    if plat == "darwin":
        args = [*cmd, "update", "--check"]
        # launchd has no jitter setting, so sleep a random 0 to 3600 seconds first.
        shell_cmd = "sleep $((RANDOM % 3600)); exec " + " ".join(shlex.quote(a) for a in args)
        arg_xml = "\n".join(
            f"    <string>{_xml_escape(a)}</string>" for a in ("/bin/sh", "-c", shell_cmd)
        )
        plist = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
            '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
            '<plist version="1.0">\n'
            "<dict>\n"
            "  <key>Label</key>\n"
            f"  <string>{LAUNCHD_LABEL}</string>\n"
            "  <key>ProgramArguments</key>\n"
            "  <array>\n"
            f"{arg_xml}\n"
            "  </array>\n"
            "  <key>StartCalendarInterval</key>\n"
            "  <dict>\n"
            "    <key>Hour</key>\n"
            "    <integer>9</integer>\n"
            "    <key>Minute</key>\n"
            "    <integer>0</integer>\n"
            "  </dict>\n"
            "  <key>RunAtLoad</key>\n"
            "  <false/>\n"
            "</dict>\n"
            "</plist>\n"
        )
        return {f"{LAUNCHD_LABEL}.plist": plist}
    if plat == "windows":
        exe = subprocess.list2cmdline(cmd[:1])
        arguments = subprocess.list2cmdline([*cmd[1:], "update", "--check"])
        xml = (
            '<?xml version="1.0" encoding="UTF-16"?>\n'
            '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">\n'
            "  <Triggers>\n"
            "    <CalendarTrigger>\n"
            "      <StartBoundary>2027-01-01T09:00:00</StartBoundary>\n"
            "      <ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay>\n"
            "      <RandomDelay>PT1H</RandomDelay>\n"
            "    </CalendarTrigger>\n"
            "  </Triggers>\n"
            "  <Settings>\n"
            "    <StartWhenAvailable>true</StartWhenAvailable>\n"
            "    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n"
            "  </Settings>\n"
            '  <Actions Context="Author">\n'
            "    <Exec>\n"
            f"      <Command>{_xml_escape(exe)}</Command>\n"
            f"      <Arguments>{_xml_escape(arguments)}</Arguments>\n"
            "    </Exec>\n"
            "  </Actions>\n"
            "</Task>\n"
        )
        return {f"{SCHEDULE_BASENAME}.xml": xml}
    raise NilabsError(f"scheduled update checks are not supported on {plat}")


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def install_schedule(
    *,
    platform: str | None = None,
    runner: Runner | None = None,
    activate: bool = True,
    home: Path | None = None,
) -> dict[str, Any]:
    plat = _platform(platform)
    files = render_schedule_files(plat)
    out_dir = schedule_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    for name, contents in files.items():
        path = out_dir / name
        encoding = "utf-16" if plat == "windows" else "utf-8"
        path.write_text(contents, encoding=encoding)
        created.append(str(path))
    notes: list[str] = []
    user_home = home or Path.home()
    if plat == "linux":
        unit_dir = user_home / ".config" / "systemd" / "user"
        unit_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.copyfile(out_dir / name, unit_dir / name)
            created.append(str(unit_dir / name))
        if activate:
            try:
                _run(runner, ["systemctl", "--user", "daemon-reload"], 60.0)
                proc = _run(runner, ["systemctl", "--user", "enable", "--now", f"{SCHEDULE_BASENAME}.timer"], 60.0)
                notes.append("systemd user timer enabled" if proc.returncode == 0 else "could not enable the systemd user timer; run `systemctl --user enable --now nilabs-update-check.timer`")
            except (OSError, subprocess.SubprocessError) as exc:
                notes.append(f"could not enable the systemd user timer: {exc}")
    elif plat == "darwin":
        agent_dir = user_home / "Library" / "LaunchAgents"
        agent_dir.mkdir(parents=True, exist_ok=True)
        name = f"{LAUNCHD_LABEL}.plist"
        shutil.copyfile(out_dir / name, agent_dir / name)
        created.append(str(agent_dir / name))
        if activate:
            try:
                proc = _run(runner, ["launchctl", "load", str(agent_dir / name)], 60.0)
                notes.append("launchd agent loaded" if proc.returncode == 0 else "could not load the launchd agent")
            except (OSError, subprocess.SubprocessError) as exc:
                notes.append(f"could not load the launchd agent: {exc}")
    elif plat == "windows":
        if activate:
            xml_path = out_dir / f"{SCHEDULE_BASENAME}.xml"
            try:
                proc = _run(
                    runner,
                    ["schtasks", "/Create", "/TN", WINDOWS_TASK_NAME, "/XML", str(xml_path), "/F"],
                    60.0,
                )
                notes.append("scheduled task created" if proc.returncode == 0 else "could not create the scheduled task")
            except (OSError, subprocess.SubprocessError) as exc:
                notes.append(f"could not create the scheduled task: {exc}")
    return {
        "ok": True,
        "platform": plat,
        "schedule": "daily nilabs update --check, with up to 1 hour of jitter",
        "created": created,
        "notes": notes,
    }


def remove_schedule(
    *,
    platform: str | None = None,
    runner: Runner | None = None,
    activate: bool = True,
    home: Path | None = None,
) -> dict[str, Any]:
    plat = _platform(platform)
    removed: list[str] = []
    notes: list[str] = []
    user_home = home or Path.home()
    targets: list[Path] = [schedule_dir() / name for name in render_schedule_files(plat)]
    if plat == "linux":
        if activate:
            try:
                _run(runner, ["systemctl", "--user", "disable", "--now", f"{SCHEDULE_BASENAME}.timer"], 60.0)
            except (OSError, subprocess.SubprocessError):
                pass
        targets += [user_home / ".config" / "systemd" / "user" / name for name in render_schedule_files(plat)]
    elif plat == "darwin":
        agent = user_home / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
        if activate and agent.exists():
            try:
                _run(runner, ["launchctl", "unload", str(agent)], 60.0)
            except (OSError, subprocess.SubprocessError):
                pass
        targets.append(agent)
    elif plat == "windows" and activate:
        try:
            _run(runner, ["schtasks", "/Delete", "/TN", WINDOWS_TASK_NAME, "/F"], 60.0)
        except (OSError, subprocess.SubprocessError):
            pass
    for path in targets:
        if path.exists():
            path.unlink()
            removed.append(str(path))
    if plat == "linux" and activate:
        try:
            _run(runner, ["systemctl", "--user", "daemon-reload"], 60.0)
        except (OSError, subprocess.SubprocessError):
            pass
    return {"ok": True, "platform": plat, "removed": removed, "notes": notes}


def offer_schedule_at_install(
    *,
    schedule_updates: bool,
    assume_yes: bool,
    interactive: bool,
    prompt: Callable[[str], str] = input,
    installer: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Offer the daily check after install-local. Default is No."""
    install = installer or install_schedule
    if schedule_updates:
        return {"enabled": True, "result": install()}
    if assume_yes or not interactive:
        return {"enabled": False, "reason": "not enabled; run `nilabs update --install-schedule` to turn on daily checks"}
    try:
        answer = prompt("Check for model updates daily? The check only reports. [y/N] ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().lower() in ("y", "yes"):
        return {"enabled": True, "result": install()}
    return {"enabled": False, "reason": "daily update check stays off"}
