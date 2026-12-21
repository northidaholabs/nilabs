"""Zero-dependency stdio JSON-RPC 2.0 MCP server for NILabs spatial-to-CAD engines.

Security invariants:
- `nilabs_run_local` ONLY contacts a loopback local engine URL; it never falls back to cloud.
- `nilabs_run_cloud` is REFUSED unless `"allow_cloud_mcp": true` is explicitly set in
  `~/.config/nilabs/config.json` (via `nilabs config set-cloud-mcp true`).
- `nilabs_read_receipt` only reads files named `receipt.json` (or ZIP members named
  `receipt.json`) whose `schema == "nilabs-receipt/v1"` — never arbitrary JSON files.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Any, TextIO

from nilabs import __version__
from nilabs.client import ENGINE_CAVEATS, RECEIPT_SCHEMA, VALID_ENGINES, NilabsClient, NilabsError, normalize_engine
from nilabs.config import NilabsConfig, is_loopback_url, load_config

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "nilabs_status",
        "description": (
            "Check health of the local NILabs air-gapped engine and whether human-approved "
            "cloud MCP execution is enabled."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "nilabs_run_local",
        "description": (
            "Run a NILabs spatial-to-CAD engine (corridor, thermal_pv, gpr, or sonar/bathy) "
            "strictly on the local loopback engine container. Never uploads files to the cloud. "
            "Returns compact JSON with output file paths (DXF, GeoJSON, CSV, QA HTML), SHA-256 receipt, and caveat."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "engine": {
                    "type": "string",
                    "enum": [*VALID_ENGINES, "bathy"],
                    "description": "Spatial engine: corridor (LiDAR), thermal_pv (Solar), gpr (Subsurface), sonar/bathy (Bathymetry).",
                },
                "input_path": {
                    "type": "string",
                    "description": "Absolute or relative path to the input sensor file on this machine.",
                },
                "out_dir": {
                    "type": "string",
                    "description": "Directory where the deliverable ZIP and extracted DXF/QA/receipt files will be written.",
                },
                "options": {
                    "type": "object",
                    "description": "Optional engine-specific boolean/preset options (e.g. include_curb, cad_standard).",
                },
            },
            "required": ["engine", "input_path", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "nilabs_run_cloud",
        "description": (
            "Run a NILabs spatial-to-CAD engine on the hosted NILabs cloud GPU worker "
            "(https://northidaholabs.com/api/corridor). Uploads the input file to AWS S3 (auto-purged after processing). "
            "Refused unless a human explicitly ran `nilabs config set-cloud-mcp true`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "engine": {
                    "type": "string",
                    "enum": [*VALID_ENGINES, "bathy"],
                    "description": "Spatial engine: corridor, thermal_pv, gpr, or sonar/bathy.",
                },
                "input_path": {
                    "type": "string",
                    "description": "Path to the input sensor file to upload to the NILabs cloud worker.",
                },
                "out_dir": {
                    "type": "string",
                    "description": "Directory where the downloaded deliverable ZIP and extracted artifacts will be written.",
                },
                "options": {
                    "type": "object",
                    "description": "Optional engine-specific options.",
                },
            },
            "required": ["engine", "input_path", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "nilabs_read_receipt",
        "description": "Read a NILabs receipt.json (schema nilabs-receipt/v1) from an output directory, receipt.json path, or deliverable ZIP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to receipt.json, an extracted deliverable directory, or a deliverable .zip.",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
]


def _validate_receipt_doc(doc: Any, source: Path) -> dict[str, Any]:
    if not isinstance(doc, dict) or doc.get("schema") != RECEIPT_SCHEMA:
        raise NilabsError(f"not a valid {RECEIPT_SCHEMA} file: {source}")
    return doc


def _read_receipt_from_path(target: Path) -> dict[str, Any]:
    max_receipt_bytes = 1024 * 1024
    if target.is_dir():
        candidate = target / "receipt.json"
        if not candidate.is_file():
            raise NilabsError(f"receipt.json not found in directory: {target}")
        if candidate.stat().st_size > max_receipt_bytes:
            raise NilabsError(f"receipt.json exceeds {max_receipt_bytes} byte limit")
        return _validate_receipt_doc(json.loads(candidate.read_text(encoding="utf-8")), candidate)
    if target.is_file() and target.suffix.lower() == ".zip":
        try:
            with zipfile.ZipFile(target, "r") as zf:
                if "receipt.json" not in zf.namelist():
                    raise NilabsError(f"receipt.json not found inside ZIP: {target}")
                info = zf.getinfo("receipt.json")
                if info.file_size > max_receipt_bytes:
                    raise NilabsError(f"receipt.json inside ZIP exceeds {max_receipt_bytes} byte limit")
                with zf.open(info, "r") as fh:
                    raw = fh.read(max_receipt_bytes + 1)
                if len(raw) > max_receipt_bytes:
                    raise NilabsError(f"receipt.json inside ZIP exceeds {max_receipt_bytes} byte limit")
                doc = json.loads(raw.decode("utf-8"))
        except zipfile.BadZipFile as exc:
            raise NilabsError(f"corrupt ZIP file: {exc}") from exc
        return _validate_receipt_doc(doc, target)
    if target.is_file():
        if target.name != "receipt.json":
            raise NilabsError(
                "nilabs_read_receipt only accepts a file named receipt.json, a deliverable directory, or a .zip"
            )
        if target.stat().st_size > max_receipt_bytes:
            raise NilabsError(f"receipt.json exceeds {max_receipt_bytes} byte limit")
        return _validate_receipt_doc(json.loads(target.read_text(encoding="utf-8")), target)
    raise NilabsError(f"path not found: {target}")


def dispatch_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    config_path: Path | None = None,
    poll_s: float = 2.0,
) -> tuple[bool, dict[str, Any]]:
    """Execute one MCP tool call and return `(is_error, payload)`."""
    try:
        cfg: NilabsConfig = load_config(config_path)
    except (OSError, ValueError) as exc:
        return True, {"error": f"failed to load NILabs config: {exc}"}

    if name == "nilabs_status":
        local_url = cfg.resolved_local_url()
        local_status: dict[str, Any]
        if not is_loopback_url(local_url):
            local_status = {"reachable": False, "url": local_url, "error": "local_url must be a loopback address"}
        else:
            local_client = NilabsClient(local_url, execution="local", token=cfg.resolved_local_token(), timeout_s=5.0)
            try:
                local_status = {"reachable": True, "url": local_url, "health": local_client.health()}
            except NilabsError as exc:
                local_status = {"reachable": False, "url": local_url, "error": str(exc)}

        cloud_status: dict[str, Any] = {
            "allow_cloud_mcp": cfg.allow_cloud_mcp,
            "url": cfg.resolved_cloud_url(),
            "token_configured": bool(cfg.resolved_cloud_token()),
        }
        if cfg.allow_cloud_mcp and cfg.resolved_cloud_token():
            cloud_client = NilabsClient(
                cfg.resolved_cloud_url(),
                execution="cloud",
                token=cfg.resolved_cloud_token(),
                timeout_s=10.0,
            )
            try:
                cloud_status["account"] = cloud_client.me()
            except NilabsError as exc:
                cloud_status["error"] = str(exc)

        return False, {
            "local": local_status,
            "cloud": cloud_status,
            "engines": list(VALID_ENGINES),
        }

    if name == "nilabs_read_receipt":
        raw_path = str(arguments.get("path") or "").strip()
        if not raw_path:
            return True, {"error": "path is required"}
        try:
            doc = _read_receipt_from_path(Path(raw_path).expanduser())
            return False, doc
        except (NilabsError, OSError, ValueError) as exc:
            return True, {"error": str(exc)}

    if name in ("nilabs_run_local", "nilabs_run_cloud"):
        is_cloud = name == "nilabs_run_cloud"
        if is_cloud and not cfg.allow_cloud_mcp:
            return True, {
                "status": "refused",
                "code": "cloud_mcp_disabled",
                "error": (
                    "Cloud execution from MCP is disabled by default to prevent accidental upload of sensitive files. "
                    "A human must explicitly run `nilabs config set-cloud-mcp true` to allow cloud MCP runs."
                ),
            }

        raw_engine = str(arguments.get("engine") or "").strip()
        raw_input = str(arguments.get("input_path") or "").strip()
        raw_out = str(arguments.get("out_dir") or "").strip()
        options = arguments.get("options")
        if not raw_engine or not raw_input or not raw_out:
            return True, {"error": "engine, input_path, and out_dir are required"}
        if options is not None and not isinstance(options, dict):
            return True, {"error": "options must be an object"}

        try:
            engine = normalize_engine(raw_engine)
        except ValueError as exc:
            return True, {"error": str(exc)}

        if is_cloud:
            token = cfg.resolved_cloud_token()
            if not token:
                return True, {
                    "status": "refused",
                    "code": "cloud_auth_required",
                    "error": "No cloud token configured. Run `nilabs auth --email <you@company.com>` or `nilabs auth --api-key <nilc_...>`.",
                }
            client = NilabsClient(cfg.resolved_cloud_url(), execution="cloud", token=token)
        else:
            local_url = cfg.resolved_local_url()
            if not is_loopback_url(local_url):
                return True, {
                    "status": "refused",
                    "code": "non_loopback_local_url",
                    "error": f"nilabs_run_local requires a loopback local_url (127.0.0.1 / localhost / ::1); got {local_url!r}",
                }
            client = NilabsClient(local_url, execution="local", token=cfg.resolved_local_token())

        try:
            res = client.run(
                engine,
                Path(raw_input).expanduser(),
                Path(raw_out).expanduser(),
                options=options,
                poll_s=poll_s,
            )
            return False, res.to_dict()
        except (NilabsError, OSError, ValueError) as exc:
            return True, {
                "status": "refused",
                "execution": "cloud" if is_cloud else "local",
                "engine": engine,
                "error": str(exc),
                "caveat": ENGINE_CAVEATS[engine],
            }

    return True, {"error": f"unknown tool: {name}"}


def handle_rpc_message(
    msg: dict[str, Any],
    *,
    config_path: Path | None = None,
    poll_s: float = 2.0,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return the response dict (or None for notifications)."""
    is_notification = "id" not in msg
    req_id = msg.get("id")
    method = msg.get("method")

    if is_notification:
        return None

    try:
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "nilabs", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            params = msg.get("params")
            if not isinstance(params, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "params must be an object"},
                }
            tool_name = str(params.get("name") or "")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "tool arguments must be an object"},
                }
            is_error, payload = dispatch_tool(tool_name, arguments, config_path=config_path, poll_s=poll_s)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": is_error,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"method not found: {method}"},
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": f"internal error: {exc}"},
        }


def serve_stdio(
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
    *,
    config_path: Path | None = None,
    poll_s: float = 2.0,
) -> int:
    reader = in_stream or sys.stdin
    writer = out_stream or sys.stdout
    for raw_line in reader:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"parse error: {exc}"},
            }
            writer.write(json.dumps(err_resp) + "\n")
            writer.flush()
            continue
        if not isinstance(msg, dict):
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "invalid request: JSON-RPC message must be an object"},
            }
            writer.write(json.dumps(err_resp) + "\n")
            writer.flush()
            continue
        resp = handle_rpc_message(msg, config_path=config_path, poll_s=poll_s)
        if resp is not None:
            writer.write(json.dumps(resp) + "\n")
            writer.flush()
    return 0
