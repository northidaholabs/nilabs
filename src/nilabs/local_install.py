"""Air-gapped local weight installer.

Security invariants:
- `version` and `filename` are single safe path components. Empty values, `..`,
  absolute paths, separators, control bytes, and any resolved path outside `dest`
  are rejected before a download starts.
- Bytes are streamed to a temp file created with `O_NOFOLLOW` against a
  directory file descriptor. SHA-256 and the exact byte count are checked
  before `os.rename` on that same descriptor publishes the weight.
- Any mismatch or download error deletes the temp file and does not replace an
  existing installed file.
- `latest.json` is published with the same temp-file + `os.replace` pattern.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shlex
import shutil
import stat
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from nilabs.client import DOWNLOAD_CHUNK_BYTES, LOCAL_BUNDLE_ENGINES, NilabsClient, NilabsError, normalize_engine
from nilabs.config import DEFAULT_LOCAL_URL, is_loopback_url

LATEST_SCHEMA = "nilabs-local-weights/v1"
MODEL_LINK_NAME = "model.pt"
CONTAINER_IMAGE = "northidaholabs/nil-corridor:latest"
# Corridor weights are hundreds of MB to a few GB. Cap a single artifact so a
# hostile bundle cannot request an unbounded write.
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024 * 1024
_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_TOKEN_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class PlannedArtifact:
    engine: str
    kind: str
    version: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    target: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "kind": self.kind,
            "version": self.version,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "target": str(self.target),
        }


def default_models_dir() -> Path:
    return Path.home() / ".nilabs" / "models"


def default_pcc_models_dir() -> Path:
    return Path.home() / ".local" / "share" / "pointcloudcraft" / "models"


def default_license_dest() -> Path:
    return Path.home() / ".config" / "nilabs" / "nilabs.lic"


_ALLOWED_NILM_ZIP_NAMES = frozenset({"nilabs.lic", "model-manifest.json"})
_FORBIDDEN_PLAINTEXT_EXTS = frozenset({".onnx", ".pt", ".pth"})


def validate_install_component(label: str, value: Any) -> str:
    """Reject a version or filename that could escape the destination directory."""
    if not isinstance(value, str) or value == "":
        raise NilabsError(f"invalid artifact {label}: empty or not a string")
    if _CONTROL_RE.search(value):
        raise NilabsError(f"invalid artifact {label}: contains control characters")
    if value.startswith("/") or value.startswith("\\"):
        raise NilabsError(f"invalid artifact {label}: absolute path")
    if "/" in value or "\\" in value:
        raise NilabsError(f"invalid artifact {label}: path separator")
    if value in (".", "..") or ".." in value:
        raise NilabsError(f"invalid artifact {label}: path traversal")
    if not _COMPONENT_RE.fullmatch(value):
        raise NilabsError(f"invalid artifact {label}: unsupported character")
    return value


def destination_root(dest: Path) -> Path:
    return dest.expanduser().resolve()


def artifact_target(dest: Path, version: str, filename: str) -> Path:
    """Return `<dest>/<version>/<filename>` or raise if it escapes `dest`."""
    version = validate_install_component("version", version)
    filename = validate_install_component("filename", filename)
    root = destination_root(dest)
    target = (root / version / filename).resolve()
    try:
        relative = target.relative_to(root)
    except ValueError as exc:
        raise NilabsError(f"artifact path escapes destination: {version}/{filename}") from exc
    if relative.parts != (version, filename):
        raise NilabsError(f"artifact path escapes destination: {version}/{filename}")
    if root != target and root not in target.parents:
        raise NilabsError(f"artifact path escapes destination: {version}/{filename}")
    return target


def _require_token(label: str, value: Any) -> str:
    if not isinstance(value, str) or not _TOKEN_RE.fullmatch(value):
        raise NilabsError(f"invalid artifact {label}")
    return value


def _require_sha256(value: Any, filename: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise NilabsError(f"invalid sha256 for {filename!r}")
    return value.lower()


def _require_size(value: Any, filename: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise NilabsError(f"invalid size_bytes for {filename!r}")
    if value < 1 or value > MAX_ARTIFACT_BYTES:
        raise NilabsError(f"invalid size_bytes for {filename!r}")
    return value


def _require_url(value: Any) -> str:
    if not isinstance(value, str) or not value or _CONTROL_RE.search(value):
        raise NilabsError("invalid artifact url")
    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise NilabsError("invalid artifact url")
    if scheme == "http" and not is_loopback_url(value):
        raise NilabsError("artifact url must use https")
    return value


def plan_local_install(bundle: dict[str, Any], dest: Path, *, engine: str) -> list[PlannedArtifact]:
    """Validate a local-bundle document and return install targets. Does not write."""
    raw_key = engine.strip().lower()
    if raw_key == "all":
        key = "all"
    else:
        try:
            key = normalize_engine(raw_key)
        except ValueError:
            key = raw_key
    if key not in LOCAL_BUNDLE_ENGINES:
        allowed = ", ".join(LOCAL_BUNDLE_ENGINES)
        raise NilabsError(f"unsupported local bundle engine {engine!r}; choose one of {allowed}")
    if not isinstance(bundle, dict):
        raise NilabsError("local bundle response was not an object")
    if bundle.get("local_entitled") is not True:
        raise NilabsError("local bundle is not entitled")
    raw_artifacts = bundle.get("artifacts")
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        raise NilabsError("local bundle contained no artifacts")
    if len(raw_artifacts) > 32:
        raise NilabsError("local bundle contained too many artifacts")

    planned: list[PlannedArtifact] = []
    seen: set[tuple[str, str]] = set()
    for item in raw_artifacts:
        if not isinstance(item, dict):
            raise NilabsError("local bundle artifact was not an object")
        art_engine = _require_token("engine", item.get("engine"))
        if key in ("nilm", "corridor_nilm"):
            if art_engine not in ("nilm", "corridor_nilm"):
                raise NilabsError(f"bundle returned unexpected engine {art_engine!r}")
        elif key != "all" and art_engine != key:
            raise NilabsError(f"bundle returned unexpected engine {art_engine!r}")
        kind = _require_token("kind", item.get("kind"))
        version = item.get("version")
        filename = item.get("filename")
        # Validate names before using them in any other error string.
        version_s = validate_install_component("version", version)
        filename_s = validate_install_component("filename", filename)
        target = artifact_target(dest, version_s, filename_s)
        ident = (version_s, filename_s)
        if ident in seen:
            raise NilabsError(f"duplicate artifact path {version_s}/{filename_s}")
        seen.add(ident)
        planned.append(
            PlannedArtifact(
                engine=art_engine,
                kind=kind,
                version=version_s,
                filename=filename_s,
                url=_require_url(item.get("url")),
                sha256=_require_sha256(item.get("sha256"), filename_s),
                size_bytes=_require_size(item.get("size_bytes"), filename_s),
                target=target,
            )
        )
    return planned


def _nofollow_flags(base: int) -> int:
    if hasattr(os, "O_NOFOLLOW"):
        return base | os.O_NOFOLLOW
    return base


def _write_all(fd: int, data: bytes | bytearray | memoryview) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise NilabsError("short write while staging download")
        view = view[written:]


def _open_dir(path: Path) -> int:
    try:
        return os.open(path, _nofollow_flags(os.O_RDONLY | os.O_DIRECTORY))
    except OSError as exc:
        raise NilabsError(f"refusing to open directory: {exc}") from exc


def _open_version_dir(root_fd: int, version: str) -> int:
    try:
        os.mkdir(version, 0o755, dir_fd=root_fd)
    except FileExistsError:
        pass
    try:
        return os.open(version, _nofollow_flags(os.O_RDONLY | os.O_DIRECTORY), dir_fd=root_fd)
    except OSError as exc:
        raise NilabsError(f"refusing symlink version directory: {version}") from exc


def _unlink_at(dir_fd: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=dir_fd)
    except OSError:
        pass


def _stage_artifact(client: NilabsClient, dir_fd: int, art: PlannedArtifact) -> tuple[str, tuple[int, int]]:
    """Stream `art` into a no-follow temp file. Return the temp name and inode identity."""
    tmp_name = f".{art.filename}.{secrets.token_hex(8)}.partial"
    fd = os.open(tmp_name, _nofollow_flags(os.O_WRONLY | os.O_CREAT | os.O_EXCL), 0o600, dir_fd=dir_fd)
    try:
        try:
            hasher = hashlib.sha256()
            written = 0
            with client.open_download(art.url) as resp:
                while True:
                    chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    if not isinstance(chunk, (bytes, bytearray)):
                        raise NilabsError(f"download returned non-bytes for {art.filename}")
                    if written + len(chunk) > art.size_bytes:
                        raise NilabsError(
                            f"size mismatch for {art.filename}: download exceeded declared size_bytes ({art.size_bytes})"
                        )
                    hasher.update(chunk)
                    _write_all(fd, chunk)
                    written += len(chunk)
            os.fsync(fd)
            if written != art.size_bytes:
                raise NilabsError(
                    f"size mismatch for {art.filename}: expected {art.size_bytes} bytes, got {written}"
                )
            digest = hasher.hexdigest()
            if not hmac.compare_digest(digest, art.sha256):
                raise NilabsError(f"sha256 mismatch for {art.filename}: expected {art.sha256}, got {digest}")
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise NilabsError(f"staged download is not a regular file: {art.filename}")
            ident = (st.st_dev, st.st_ino)
            named = os.lstat(tmp_name, dir_fd=dir_fd)
            if not stat.S_ISREG(named.st_mode) or (named.st_dev, named.st_ino) != ident:
                raise NilabsError(f"staged download changed before publish: {art.filename}")
            return tmp_name, ident
        except Exception:
            _unlink_at(dir_fd, tmp_name)
            raise
    finally:
        os.close(fd)


def _publish_staged(dir_fd: int, art: PlannedArtifact, tmp_name: str, ident: tuple[int, int], root: Path) -> None:
    named = os.lstat(tmp_name, dir_fd=dir_fd)
    if not stat.S_ISREG(named.st_mode) or (named.st_dev, named.st_ino) != ident:
        raise NilabsError(f"staged download changed before publish: {art.filename}")
    os.chmod(tmp_name, 0o644, dir_fd=dir_fd, follow_symlinks=False)
    os.replace(tmp_name, art.filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    published = os.lstat(art.filename, dir_fd=dir_fd)
    visible = os.lstat(root / art.version / art.filename)
    if (
        not stat.S_ISREG(published.st_mode)
        or (published.st_dev, published.st_ino) != ident
        or stat.S_ISLNK(visible.st_mode)
        or (visible.st_dev, visible.st_ino) != ident
    ):
        _unlink_at(dir_fd, art.filename)
        raise NilabsError(f"staged download escaped destination: {art.filename}")


def _atomic_write_at(dir_fd: int, name: str, payload: bytes, visible: Path, *, mode: int = 0o644) -> None:
    tmp_name = f".{name}.{secrets.token_hex(8)}.tmp"
    fd = os.open(tmp_name, _nofollow_flags(os.O_WRONLY | os.O_CREAT | os.O_EXCL), mode, dir_fd=dir_fd)
    try:
        try:
            _write_all(fd, payload)
            os.fsync(fd)
        except Exception:
            _unlink_at(dir_fd, tmp_name)
            raise
    finally:
        os.close(fd)
    try:
        os.chmod(tmp_name, mode, dir_fd=dir_fd, follow_symlinks=False)
        os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        published = os.lstat(name, dir_fd=dir_fd)
        visible_stat = os.lstat(visible)
        if stat.S_ISLNK(visible_stat.st_mode) or (visible_stat.st_dev, visible_stat.st_ino) != (
            published.st_dev,
            published.st_ino,
        ):
            _unlink_at(dir_fd, name)
            raise NilabsError(f"{name} escaped destination")
    except Exception:
        _unlink_at(dir_fd, tmp_name)
        raise


def _corridor_model(artifacts: list[PlannedArtifact]) -> PlannedArtifact | None:
    models = [art for art in artifacts if art.engine == "corridor" and art.kind == "model"]
    return models[-1] if models else None


def _symlink_in_dir(dir_fd: int, root: Path, name: str, target: str) -> None:
    """Create a symlink inside the directory fd, not through a replaced path."""
    proc_dir = f"/proc/self/fd/{dir_fd}"
    if os.path.isdir(proc_dir):
        os.symlink(target, os.path.join(proc_dir, name))
        return
    os.symlink(target, root / name)


def _publish_model_pointer(root: Path, art: PlannedArtifact, root_fd: int) -> str:
    """Point `<dest>/model.pt` at the corridor model. Copy if the OS refuses symlinks."""
    try:
        existing = os.lstat(MODEL_LINK_NAME, dir_fd=root_fd)
    except FileNotFoundError:
        existing = None
    if existing is not None and stat.S_ISDIR(existing.st_mode):
        raise NilabsError("model.pt destination is a directory")
    rel = f"{art.version}/{art.filename}"
    tmp_name = f".{MODEL_LINK_NAME}.{secrets.token_hex(8)}.tmp"
    try:
        try:
            _symlink_in_dir(root_fd, root, tmp_name, rel)
        except OSError:
            _unlink_at(root_fd, tmp_name)
            _copy_regular_file(art.target, tmp_name, dir_fd=root_fd)
            os.replace(tmp_name, MODEL_LINK_NAME, src_dir_fd=root_fd, dst_dir_fd=root_fd)
            return "copy"
        os.replace(tmp_name, MODEL_LINK_NAME, src_dir_fd=root_fd, dst_dir_fd=root_fd)
    except Exception:
        _unlink_at(root_fd, tmp_name)
        raise
    _assert_same_directory(root, root_fd)
    if os.readlink(MODEL_LINK_NAME, dir_fd=root_fd) != rel:
        _unlink_at(root_fd, MODEL_LINK_NAME)
        raise NilabsError("model.pt symlink target mismatch")
    return "symlink"


def _assert_same_directory(path: Path, dir_fd: int) -> None:
    expected = os.fstat(dir_fd)
    fd = _open_dir(path)
    try:
        current = os.fstat(fd)
    finally:
        os.close(fd)
    if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
        raise NilabsError("destination directory changed during install")


def _copy_regular_file(src: Path, dst_name: str, *, dir_fd: int) -> None:
    src_fd = os.open(src, _nofollow_flags(os.O_RDONLY))
    try:
        st = os.fstat(src_fd)
        if not stat.S_ISREG(st.st_mode):
            raise NilabsError("corridor model is not a regular file")
        dst_fd = os.open(
            dst_name,
            _nofollow_flags(os.O_WRONLY | os.O_CREAT | os.O_EXCL),
            0o644,
            dir_fd=dir_fd,
        )
        try:
            while True:
                chunk = os.read(src_fd, DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                _write_all(dst_fd, chunk)
            os.fsync(dst_fd)
        except Exception:
            _unlink_at(dir_fd, dst_name)
            raise
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)


def launch_command(dest: Path) -> str:
    """One-line container launch that mounts installed weights read-only at /models."""
    root = destination_root(dest)
    runtime = "podman" if shutil.which("podman") else "docker"
    volume = shlex.quote(f"{root}:/models:ro")
    return (
        f"{runtime} run --rm --name nil-corridor -p 127.0.0.1:8787:8787 -v {volume} {CONTAINER_IMAGE}"
    )


def config_set_local_command() -> str:
    return f"nilabs config set-local {DEFAULT_LOCAL_URL}"


def _latest_document(root: Path, bundle: dict[str, Any], artifacts: list[PlannedArtifact]) -> dict[str, Any]:
    expires = bundle.get("local_expires_at")
    return {
        "schema": LATEST_SCHEMA,
        "installed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "local_entitled": True,
        "local_expires_at": expires if isinstance(expires, str) else None,
        "artifacts": [
            {
                "engine": art.engine,
                "kind": art.kind,
                "version": art.version,
                "filename": art.filename,
                "relative_path": f"{art.version}/{art.filename}",
                "sha256": art.sha256,
                "size_bytes": art.size_bytes,
            }
            for art in artifacts
        ],
        "model_pointer": _model_pointer_rel(artifacts),
        "dest": str(root),
    }


def _model_pointer_rel(artifacts: list[PlannedArtifact]) -> str | None:
    model = _corridor_model(artifacts)
    if model is None:
        return None
    return f"{model.version}/{model.filename}"


def _unpack_verified_nilm_zip(
    zip_path: Path,
    *,
    version: str,
    pcc_models_dir: Path,
    license_dest: Path,
) -> dict[str, Any]:
    """Safely unpack a verified `.nilm` buyer bundle ZIP into PointCloudCraft's model dir + `nilabs.lic`."""
    safe_ver = validate_install_component("version", version)
    model_dir_name = f"corridor-{safe_ver}" if not safe_ver.startswith("corridor-") else safe_ver
    pcc_root = pcc_models_dir.expanduser().resolve()
    target_model_dir = (pcc_root / model_dir_name).resolve()
    try:
        rel = target_model_dir.relative_to(pcc_root)
    except ValueError as exc:
        raise NilabsError(f"nilm model dir escapes pcc_models_dir: {model_dir_name}") from exc
    if rel.parts != (model_dir_name,):
        raise NilabsError(f"nilm model dir escapes pcc_models_dir: {model_dir_name}")

    # Pass 1: strictly validate every member before writing a single byte.
    members: list[tuple[zipfile.ZipInfo, str]] = []
    total_uncompressed = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if not infos:
            raise NilabsError("nilm bundle ZIP is empty")
        for info in infos:
            if info.is_dir():
                raise NilabsError(f"unexpected directory entry in nilm bundle ZIP: {info.filename!r}")
            # Reject symlinks (Unix mode 0120000 in upper 16 bits of external_attr)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == stat.S_IFLNK:
                raise NilabsError(f"refusing symlink in nilm bundle ZIP: {info.filename!r}")
            name = validate_install_component("zip member", info.filename)
            suffix = Path(name).suffix.lower()
            if suffix in _FORBIDDEN_PLAINTEXT_EXTS:
                raise NilabsError(f"refusing plaintext weight file in nilm bundle ZIP: {name}")
            if suffix != ".nilm" and name not in _ALLOWED_NILM_ZIP_NAMES:
                raise NilabsError(f"unexpected file in nilm bundle ZIP: {name}")
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_ARTIFACT_BYTES:
                raise NilabsError("nilm bundle ZIP exceeds maximum uncompressed size")
            members.append((info, name))

        names_set = {name for _, name in members}
        if "nilabs.lic" not in names_set or "model-manifest.json" not in names_set:
            raise NilabsError("nilm bundle ZIP missing required nilabs.lic or model-manifest.json")
        if not any(n.endswith(".nilm") for n in names_set):
            raise NilabsError("nilm bundle ZIP missing .nilm encrypted weights")

        # Pass 2: atomic write into target_model_dir + 0600 copy of nilabs.lic into license_dest.
        target_model_dir.mkdir(parents=True, exist_ok=True)
        model_fd = _open_dir(target_model_dir)
        lic_bytes: bytes | None = None
        unpacked: list[str] = []
        try:
            for info, name in members:
                data = zf.read(info)
                _atomic_write_at(model_fd, name, data, target_model_dir / name)
                unpacked.append(name)
                if name == "nilabs.lic":
                    lic_bytes = data
        finally:
            os.close(model_fd)

    lic_target = license_dest.expanduser().resolve()
    lic_target.parent.mkdir(parents=True, exist_ok=True)
    lic_parent_fd = _open_dir(lic_target.parent)
    try:
        assert lic_bytes is not None
        _atomic_write_at(lic_parent_fd, lic_target.name, lic_bytes, lic_target)
        os.chmod(lic_target, 0o600)
    finally:
        os.close(lic_parent_fd)

    return {
        "pcc_model_dir": str(target_model_dir),
        "license_path": str(lic_target),
        "unpacked_files": sorted(unpacked),
    }


def install_local_weights(
    client: NilabsClient,
    dest: Path,
    *,
    engine: str = "all",
    dry_run: bool = False,
    pcc_models_dir: Path | None = None,
    license_dest: Path | None = None,
) -> dict[str, Any]:
    """Download, verify, and publish a local-bundle. `--dry-run` writes nothing."""
    raw_engine = engine.strip().lower()
    if raw_engine in ("all", "nilm", "corridor_nilm"):
        bundle_engine = raw_engine
    else:
        try:
            bundle_engine = normalize_engine(raw_engine)
        except ValueError as exc:
            raise NilabsError(str(exc)) from exc
    bundle = client.local_bundle(bundle_engine)
    if bundle.get("nilm_fulfillment_status") == "pending" and not bundle.get("artifacts"):
        return {
            "ok": False,
            "pending": True,
            "engine": bundle_engine,
            "local_entitled": bool(bundle.get("local_entitled", True)),
            "local_expires_at": bundle.get("local_expires_at"),
            "nilm_fulfillment_status": "pending",
            "message": "Your watermarked .nilm bundle is being minted. Re-run `nilabs install-local --engine nilm` in a moment.",
        }
    planned = plan_local_install(bundle, dest, engine=bundle_engine)
    root = destination_root(dest)
    report: dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "engine": bundle_engine,
        "dest": str(root),
        "local_entitled": True,
        "local_expires_at": bundle.get("local_expires_at") if isinstance(bundle.get("local_expires_at"), str) else None,
        "artifacts": [art.to_dict() for art in planned],
        "launch_command": launch_command(root),
        "config_command": config_set_local_command(),
        "onnx_command": f"nilabs onnx inspect --dir {root / 'onnx'}",
        "zero_docker_onnx": True,
    }
    if dry_run:
        return report

    if root.exists() and not root.is_dir():
        raise NilabsError(f"destination is not a directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if root.resolve() != destination_root(dest):
        raise NilabsError(f"destination escapes install directory: {root}")

    root_fd = -1
    version_fds: dict[str, int] = {}
    staged: list[tuple[PlannedArtifact, str, tuple[int, int]]] = []
    try:
        root_fd = _open_dir(root)
        for art in planned:
            if art.version not in version_fds:
                version_fds[art.version] = _open_version_dir(root_fd, art.version)
            tmp_name, ident = _stage_artifact(client, version_fds[art.version], art)
            staged.append((art, tmp_name, ident))
        for art, tmp_name, ident in staged:
            _publish_staged(version_fds[art.version], art, tmp_name, ident, root)
        document = _latest_document(root, bundle, planned)
        payload = (json.dumps(document, indent=2) + "\n").encode("utf-8")
        _atomic_write_at(root_fd, "latest.json", payload, root / "latest.json")
        model = _corridor_model(planned)
        pointer = _publish_model_pointer(root, model, root_fd) if model is not None else None
    except Exception:
        for art, tmp_name, _ident in staged:
            version_fd = version_fds.get(art.version)
            if version_fd is not None and tmp_name:
                _unlink_at(version_fd, tmp_name)
        raise
    finally:
        for version_fd in version_fds.values():
            os.close(version_fd)
        if root_fd >= 0:
            os.close(root_fd)

    report["latest_json"] = str(root / "latest.json")
    report["model_pointer"] = pointer
    report["model_path"] = str(root / MODEL_LINK_NAME) if pointer else None

    nilm_arts = [art for art in planned if art.kind == "nilm_bundle"]
    if nilm_arts:
        nilm_art = nilm_arts[0]
        unpacked = _unpack_verified_nilm_zip(
            nilm_art.target,
            version=nilm_art.version,
            pcc_models_dir=pcc_models_dir or default_pcc_models_dir(),
            license_dest=license_dest or default_license_dest(),
        )
        report["nilm_installed"] = True
        report["pcc_model_dir"] = unpacked["pcc_model_dir"]
        report["license_path"] = unpacked["license_path"]
        report["unpacked_files"] = unpacked["unpacked_files"]
        nilm_meta = bundle.get("nilm_bundle")
        if isinstance(nilm_meta, dict) and isinstance(nilm_meta.get("license_id"), str):
            report["license_id"] = nilm_meta["license_id"]
    return report


def _read_nofollow(path: Path) -> bytes:
    try:
        fd = os.open(path, _nofollow_flags(os.O_RDONLY))
    except OSError as exc:
        raise NilabsError(f"cannot read {path.name}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise NilabsError(f"{path.name} is not a regular file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _hash_regular_file(path: Path) -> tuple[str, int]:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise NilabsError(f"cannot read weight file: {exc}") from exc
    hasher = hashlib.sha256()
    size = 0
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise NilabsError("weight path is not a regular file")
        while True:
            chunk = os.read(fd, DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            size += len(chunk)
            hasher.update(chunk)
    finally:
        os.close(fd)
    return hasher.hexdigest(), size


def _weights_result(dest: Path, *, status: str, verified: bool, detail: str, artifacts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "dest": str(dest),
        "verified": verified,
        "status": status,
        "detail": detail,
        "artifacts": artifacts or [],
    }


def verify_local_weights(dest: Path) -> dict[str, Any]:
    """Check `latest.json` plus the referenced files' existence, size, and SHA-256."""
    root = destination_root(dest)
    latest = root / "latest.json"
    if not latest.exists() and not latest.is_symlink():
        return _weights_result(root, status="missing", verified=False, detail="latest.json not found")
    try:
        raw = _read_nofollow(latest)
        doc = json.loads(raw.decode("utf-8"))
    except NilabsError as exc:
        return _weights_result(root, status="corrupt", verified=False, detail=str(exc))
    except (UnicodeError, ValueError) as exc:
        return _weights_result(root, status="corrupt", verified=False, detail=f"latest.json unreadable: {exc}")
    if not isinstance(doc, dict) or doc.get("schema") != LATEST_SCHEMA or not isinstance(doc.get("artifacts"), list):
        return _weights_result(root, status="corrupt", verified=False, detail="latest.json is not a nilabs weights manifest")
    raw_artifacts = doc["artifacts"]
    if not raw_artifacts:
        return _weights_result(root, status="corrupt", verified=False, detail="latest.json contains no artifacts")

    checked: list[dict[str, Any]] = []
    missing = 0
    failed = 0
    for item in raw_artifacts:
        entry: dict[str, Any] = {"ok": False}
        if not isinstance(item, dict):
            entry["error"] = "artifact entry is not an object"
            failed += 1
            checked.append(entry)
            continue
        version = item.get("version")
        filename = item.get("filename")
        entry["version"] = version if isinstance(version, str) else None
        entry["filename"] = filename if isinstance(filename, str) else None
        try:
            target = artifact_target(root, version, filename)
        except NilabsError as exc:
            entry["error"] = str(exc)
            failed += 1
            checked.append(entry)
            continue
        expected_sha = item.get("sha256")
        expected_size = item.get("size_bytes")
        if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
            entry["error"] = "manifest sha256 is invalid"
            failed += 1
            checked.append(entry)
            continue
        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 1:
            entry["error"] = "manifest size_bytes is invalid"
            failed += 1
            checked.append(entry)
            continue
        entry["relative_path"] = target.relative_to(root).as_posix()
        if not target.exists() and not target.is_symlink():
            entry["error"] = "file missing"
            missing += 1
            checked.append(entry)
            continue
        try:
            digest, size = _hash_regular_file(target)
        except NilabsError as exc:
            entry["error"] = str(exc)
            failed += 1
            checked.append(entry)
            continue
        if size != expected_size or not hmac.compare_digest(digest, expected_sha.lower()):
            entry["error"] = "sha256 or size mismatch"
            entry["sha256"] = digest
            entry["size_bytes"] = size
            failed += 1
            checked.append(entry)
            continue
        entry["ok"] = True
        entry["sha256"] = digest
        entry["size_bytes"] = size
        checked.append(entry)

    if failed == 0 and missing == 0 and checked:
        return _weights_result(root, status="verified", verified=True, detail="weights match latest.json", artifacts=checked)
    if failed == 0 and missing == len(checked):
        return _weights_result(root, status="missing", verified=False, detail="manifest files are missing", artifacts=checked)
    status = "missing" if failed == 0 else "corrupt"
    detail = "one or more weight files are missing" if status == "missing" else "one or more weight files failed verification"
    return _weights_result(root, status=status, verified=False, detail=detail, artifacts=checked)
