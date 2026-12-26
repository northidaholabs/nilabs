"""Zero-Docker ONNX bundle inspect, verify, and optional CPU inference.

The corridor engine exports `corridor-ground.onnx`, `corridor-vert.onnx`, and
`model-manifest.json` (schema `nilabs-corridor-onnx/v1`) so native runtimes can
score BEV tiles without a container. The nilabs package stays stdlib-only:
hash and manifest checks never import third-party code. Optional inference uses
`onnxruntime` when that package is already installed.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

from nilabs.client import CURRENT_CORRIDOR_MODEL, NilabsError
from nilabs.local_install import default_models_dir

MANIFEST_SCHEMA = "nilabs-corridor-onnx/v1"
MANIFEST_NAME = "model-manifest.json"
GROUND_ONNX_NAME = "corridor-ground.onnx"
VERT_ONNX_NAME = "corridor-vert.onnx"
_SHA256_RE_LEN = 64
REQUIRED_MANIFEST_FIELDS = (
    "schema",
    "version",
    "arch",
    "opset",
    "source_pt_sha256",
    "ground_onnx",
    "ground_sha256",
    "ground_size_bytes",
    "ground_in_channels",
    "ground_outputs",
    "vert_onnx",
    "vert_sha256",
    "vert_size_bytes",
    "vert_in_channels",
    "vert_outputs",
    "tile",
    "stride",
    "margin",
    "cell_m",
    "include_rgb",
    "include_phys",
    "include_intensity_mask",
    "multiclass",
    "ground_classes",
    "vert_classes",
)


def _is_current_corridor_model(version: Any) -> bool:
    if not isinstance(version, str):
        return False
    key = version.strip().lower().replace("_", "-")
    return key in {
        CURRENT_CORRIDOR_MODEL,
        "v6.2",
        "v6.2-multiclass",
        "prod-v6.2",
        "prod-v62-multiclass",
    }


def default_onnx_dir() -> Path:
    return default_models_dir() / "onnx"


def onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _sha256_file(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != _SHA256_RE_LEN:
        raise NilabsError(f"invalid {label}")
    try:
        int(value, 16)
    except ValueError as exc:
        raise NilabsError(f"invalid {label}") from exc
    return value.lower()


def _require_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise NilabsError(f"invalid {label}")
    return value


def load_onnx_manifest(bundle_dir: Path) -> dict[str, Any]:
    root = bundle_dir.expanduser().resolve()
    manifest_path = root / MANIFEST_NAME if root.is_dir() else root
    if manifest_path.is_dir():
        manifest_path = manifest_path / MANIFEST_NAME
    if not manifest_path.is_file():
        raise NilabsError(f"ONNX manifest not found: {manifest_path}")
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise NilabsError(f"ONNX manifest unreadable: {exc}") from exc
    if not isinstance(doc, dict):
        raise NilabsError("ONNX manifest must be a JSON object")
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise NilabsError(f"unsupported ONNX manifest schema: {doc.get('schema')!r}")
    missing = [key for key in REQUIRED_MANIFEST_FIELDS if key not in doc]
    if missing:
        raise NilabsError(f"ONNX manifest missing fields: {', '.join(missing)}")
    return doc


def _artifact_path(root: Path, name: Any, label: str) -> Path:
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
        raise NilabsError(f"invalid {label} filename")
    target = (root / name).resolve()
    if root != target and root not in target.parents:
        raise NilabsError(f"{label} path escapes bundle directory")
    return target


def inspect_onnx_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Validate manifest fields and SHA-256 / size of the exported ONNX graphs."""
    root = bundle_dir.expanduser().resolve()
    if root.is_file() and root.name == MANIFEST_NAME:
        root = root.parent
    manifest = load_onnx_manifest(root)
    ground_path = _artifact_path(root, manifest.get("ground_onnx"), "ground_onnx")
    vert_path = _artifact_path(root, manifest.get("vert_onnx"), "vert_onnx")
    artifacts: list[dict[str, Any]] = []
    for label, path, sha_key, size_key in (
        ("ground", ground_path, "ground_sha256", "ground_size_bytes"),
        ("vert", vert_path, "vert_sha256", "vert_size_bytes"),
    ):
        expected_sha = _require_sha256(manifest.get(sha_key), sha_key)
        expected_size = _require_positive_int(manifest.get(size_key), size_key)
        if not path.is_file():
            raise NilabsError(f"missing ONNX artifact: {path.name}")
        digest, size = _sha256_file(path)
        if size != expected_size or not hmac.compare_digest(digest, expected_sha):
            raise NilabsError(f"ONNX {label} hash or size mismatch for {path.name}")
        artifacts.append(
            {
                "role": label,
                "path": str(path),
                "sha256": digest,
                "size_bytes": size,
            }
        )
    version = manifest.get("version")
    return {
        "ok": True,
        "schema": MANIFEST_SCHEMA,
        "bundle_dir": str(root),
        "manifest_path": str(root / MANIFEST_NAME),
        "version": version if isinstance(version, str) else None,
        "current_corridor_model": CURRENT_CORRIDOR_MODEL,
        "matches_current_corridor_model": _is_current_corridor_model(version),
        "arch": manifest.get("arch"),
        "opset": manifest.get("opset"),
        "multiclass": manifest.get("multiclass") is True,
        "tile": manifest.get("tile"),
        "stride": manifest.get("stride"),
        "margin": manifest.get("margin"),
        "cell_m": manifest.get("cell_m"),
        "ground_in_channels": manifest.get("ground_in_channels"),
        "vert_in_channels": manifest.get("vert_in_channels"),
        "ground_classes": manifest.get("ground_classes"),
        "vert_classes": manifest.get("vert_classes"),
        "artifacts": artifacts,
        "runtime_available": onnxruntime_available(),
        "zero_docker": True,
    }


def verify_onnx_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Inspect hashes, then load ONNX Runtime sessions when the optional runtime is present."""
    report = inspect_onnx_bundle(bundle_dir)
    if not report["runtime_available"]:
        report["sessions_loaded"] = False
        report["detail"] = "onnxruntime is not installed; hash verification passed"
        return report
    import onnxruntime as ort

    sessions: dict[str, Any] = {}
    for art in report["artifacts"]:
        sess = ort.InferenceSession(art["path"], providers=["CPUExecutionProvider"])
        inputs = [i.name for i in sess.get_inputs()]
        outputs = [o.name for o in sess.get_outputs()]
        sessions[art["role"]] = {"inputs": inputs, "outputs": outputs}
    report["sessions_loaded"] = True
    report["sessions"] = sessions
    report["detail"] = "ONNX Runtime loaded both corridor graphs on CPU"
    return report


def _load_tile(path: Path, expected_channels: int, tile: int) -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise NilabsError("ONNX inference requires numpy") from exc
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".json":
        arr = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.float32)
    else:
        raise NilabsError("inference input must be a .npy or .json float32 tile")
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4:
        raise NilabsError(f"tile must have shape [B, C, {tile}, {tile}]")
    if arr.shape[2] != tile or arr.shape[3] != tile:
        raise NilabsError(f"tile spatial size must be {tile}x{tile}, got {arr.shape[2]}x{arr.shape[3]}")
    if arr.shape[1] < expected_channels:
        raise NilabsError(f"tile has {arr.shape[1]} channels; need at least {expected_channels}")
    if not np.isfinite(arr).all():
        raise NilabsError("tile contains non-finite values")
    return arr


def infer_onnx_bundle(
    bundle_dir: Path,
    tile_path: Path,
    *,
    branch: str = "both",
) -> dict[str, Any]:
    """Run CPU ONNX inference on one BEV tile. Requires optional onnxruntime and numpy."""
    if not onnxruntime_available():
        raise NilabsError("ONNX inference requires onnxruntime (pip install 'nilabs[onnx]')")
    report = inspect_onnx_bundle(bundle_dir)
    manifest = load_onnx_manifest(Path(report["bundle_dir"]))
    tile = int(manifest["tile"])
    ground_c = int(manifest["ground_in_channels"])
    vert_c = int(manifest["vert_in_channels"])
    key = branch.strip().lower()
    if key not in ("ground", "vert", "vertical", "both"):
        raise NilabsError("branch must be ground, vert, or both")
    import numpy as np
    import onnxruntime as ort

    needed = ground_c if key == "ground" else vert_c if key in ("vert", "vertical") else max(ground_c, vert_c)
    batch = _load_tile(tile_path.expanduser(), needed, tile)
    outputs: dict[str, Any] = {}

    def _run(role: str, channels: int) -> dict[str, Any]:
        sliced = batch[:, :channels, :, :]
        sess = ort.InferenceSession(
            str(Path(report["bundle_dir"]) / (GROUND_ONNX_NAME if role == "ground" else VERT_ONNX_NAME)),
            providers=["CPUExecutionProvider"],
        )
        probs = sess.run(["probs"], {"input": sliced})[0]
        if not np.isfinite(probs).all():
            raise NilabsError(f"ONNX {role} produced non-finite probabilities")
        return {
            "shape": list(probs.shape),
            "min": float(np.min(probs)),
            "max": float(np.max(probs)),
            "mean": float(np.mean(probs)),
        }

    if key in ("ground", "both"):
        outputs["ground"] = _run("ground", ground_c)
    if key in ("vert", "vertical", "both"):
        outputs["vert"] = _run("vert", vert_c)
    return {
        "ok": True,
        "bundle_dir": report["bundle_dir"],
        "version": report["version"],
        "branch": "vert" if key == "vertical" else key,
        "input": str(tile_path),
        "outputs": outputs,
        "runtime": "onnxruntime-cpu",
        "zero_docker": True,
    }


def onnx_status(models_dir: Path | None = None) -> dict[str, Any]:
    """Doctor/status helper: runtime availability plus installed ONNX bundle, if any."""
    root = (models_dir or default_models_dir()).expanduser()
    candidates = [root / "onnx", root]
    found: Path | None = None
    for cand in candidates:
        if (cand / MANIFEST_NAME).is_file():
            found = cand
            break
        if cand.is_dir():
            for child in sorted(cand.glob(f"*/{MANIFEST_NAME}")):
                found = child.parent
                break
        if found is not None:
            break
    status: dict[str, Any] = {
        "runtime_available": onnxruntime_available(),
        "zero_docker": True,
        "current_corridor_model": CURRENT_CORRIDOR_MODEL,
        "bundle_dir": str(found) if found else None,
        "verified": False,
        "detail": "no ONNX bundle installed",
    }
    if found is None:
        return status
    try:
        inspected = inspect_onnx_bundle(found)
    except (NilabsError, OSError) as exc:
        status["detail"] = str(exc)
        return status
    status["verified"] = True
    status["detail"] = "ONNX bundle hashes match model-manifest.json"
    status["version"] = inspected.get("version")
    status["multiclass"] = inspected.get("multiclass")
    status["matches_current_corridor_model"] = inspected.get("matches_current_corridor_model")
    return status
