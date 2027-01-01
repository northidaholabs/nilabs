"""Command-line interface for NILabs (`nilabs`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from nilabs import __version__
from nilabs.agent_install import install_agent
from nilabs.client import (
    ENGINE_CHOICES,
    LOCAL_BUNDLE_ENGINES,
    NilabsAPIError,
    NilabsClient,
    NilabsError,
    normalize_engine,
)
from nilabs.config import (
    DEFAULT_CLOUD_URL,
    DEFAULT_LOCAL_URL,
    default_config_path,
    is_loopback_url,
    load_config,
    save_config,
)
from nilabs.doctor import AGENT_SKILL_TARGETS, read_local_entitlement, run_doctor
from nilabs.local_install import default_models_dir, install_local_weights, verify_local_weights
from nilabs.mcp_server import serve_stdio
from nilabs.onnx_support import (
    default_onnx_dir,
    infer_onnx_bundle,
    inspect_onnx_bundle,
    onnx_status,
    verify_onnx_bundle,
)
from nilabs.update import (
    apply_update,
    check_for_updates,
    infer_engine,
    install_schedule,
    offer_schedule_at_install,
    read_update_status,
    remove_schedule,
    renewal_reminder,
    rollback_update,
)
from nilabs.watch import watch_folder


def _print_json(doc: dict[str, Any]) -> None:
    print(json.dumps(doc, indent=2))


def _cmd_status(args: argparse.Namespace, cfg_path: Path) -> int:
    cfg = load_config(cfg_path)
    try:
        weights = verify_local_weights(default_models_dir())
    except OSError as exc:
        weights = {
            "dest": str(default_models_dir()),
            "verified": False,
            "status": "missing",
            "detail": str(exc),
            "artifacts": [],
        }
    out: dict[str, Any] = {
        "config_path": str(cfg_path),
        "allow_cloud_mcp": cfg.allow_cloud_mcp,
        "local_entitled": None,
        "local_expires_at": None,
        "local_weights": weights,
    }
    check_local = args.local or not args.cloud
    check_cloud = args.cloud or not args.local

    if check_local:
        url = cfg.resolved_local_url()
        client = NilabsClient(url, execution="local", token=cfg.resolved_local_token(), timeout_s=5.0)
        try:
            out["local"] = {"reachable": True, "url": url, "health": client.health()}
        except NilabsError as exc:
            out["local"] = {"reachable": False, "url": url, "error": str(exc)}

    if check_cloud:
        url = cfg.resolved_cloud_url()
        tok = cfg.resolved_cloud_token()
        if not tok:
            out["cloud"] = {
                "authenticated": False,
                "url": url,
                "local_entitled": None,
                "local_expires_at": None,
            }
        else:
            client = NilabsClient(url, execution="cloud", token=tok, timeout_s=10.0)
            try:
                account = client.me()
                entitled, expires = read_local_entitlement(account)
                out["local_entitled"] = entitled
                out["local_expires_at"] = expires
                out["cloud"] = {
                    "authenticated": True,
                    "url": url,
                    "account": account,
                    "local_entitled": entitled,
                    "local_expires_at": expires,
                }
            except NilabsError as exc:
                out["cloud"] = {
                    "authenticated": False,
                    "url": url,
                    "error": str(exc),
                    "local_entitled": None,
                    "local_expires_at": None,
                }

    _print_json(out)
    return 0


def _cmd_auth(args: argparse.Namespace, cfg_path: Path) -> int:
    cfg = load_config(cfg_path)
    if args.api_key:
        cfg.cloud_token = args.api_key.strip()
        save_config(cfg, cfg_path)
        _print_json({"ok": True, "mode": "api_key", "config_path": str(cfg_path)})
        return 0

    if not args.email:
        print("error: provide --email or --api-key", file=sys.stderr)
        return 2
    if args.create_key and not (1 <= args.ttl_days <= 365):
        print("error: --ttl-days must be between 1 and 365", file=sys.stderr)
        return 2

    client = NilabsClient(cfg.resolved_cloud_url(), execution="cloud")
    code = args.code
    if not code:
        client.request_code(args.email)
        print(f"Sent 6-digit verification code to {args.email}.", file=sys.stderr)
        code = input("Enter 6-digit code: ").strip()
    verified = client.verify_code(args.email, code)
    token = verified.get("token")
    if not token:
        print("error: server did not return a bearer token", file=sys.stderr)
        return 1
    if args.create_key:
        authed = NilabsClient(cfg.resolved_cloud_url(), execution="cloud", token=str(token))
        minted = authed.create_api_key(label=args.label or "", ttl_days=args.ttl_days)
        api_key = minted.get("api_key")
        if not api_key:
            print("error: server did not return an api_key", file=sys.stderr)
            return 1
        cfg.cloud_token = str(api_key)
        save_config(cfg, cfg_path)
        _print_json(
            {
                "ok": True,
                "mode": "api_key",
                "key_id": minted.get("key_id"),
                "label": minted.get("label"),
                "expires_at": minted.get("expires_at"),
                "email": verified.get("email"),
                "remaining_runs": verified.get("remaining_runs"),
                "config_path": str(cfg_path),
            }
        )
        return 0
    cfg.cloud_token = str(token)
    save_config(cfg, cfg_path)
    _print_json(
        {
            "ok": True,
            "mode": "session",
            "email": verified.get("email"),
            "remaining_runs": verified.get("remaining_runs"),
            "config_path": str(cfg_path),
        }
    )
    return 0


def _cmd_config(args: argparse.Namespace, cfg_path: Path) -> int:
    cfg = load_config(cfg_path)
    if args.config_cmd == "show":
        _print_json(
            {
                "config_path": str(cfg_path),
                "local_url": cfg.resolved_local_url(),
                "local_token_set": bool(cfg.resolved_local_token()),
                "cloud_url": cfg.resolved_cloud_url(),
                "cloud_token_set": bool(cfg.resolved_cloud_token()),
                "allow_cloud_mcp": cfg.allow_cloud_mcp,
            }
        )
        return 0
    if args.config_cmd == "set-cloud-mcp":
        cfg.allow_cloud_mcp = args.value == "true"
        save_config(cfg, cfg_path)
        _print_json({"ok": True, "allow_cloud_mcp": cfg.allow_cloud_mcp, "config_path": str(cfg_path)})
        return 0
    if args.config_cmd == "set-local":
        cfg.local_url = args.url.strip().rstrip("/")
        if args.token is not None:
            cfg.local_token = args.token.strip() or None
        save_config(cfg, cfg_path)
        _print_json({"ok": True, "local_url": cfg.local_url, "local_token_set": bool(cfg.local_token)})
        return 0
    return 2


def _print_local_not_entitled(exc: NilabsAPIError) -> None:
    body = exc.body if isinstance(exc.body, dict) else {}
    message = body.get("message")
    if not isinstance(message, str) or not message.strip():
        message = "Local engine weights are not entitled or the entitlement has expired."
    print(f"error: {' '.join(message.split())}", file=sys.stderr)
    code = body.get("error")
    if isinstance(code, str) and code.strip():
        print(f"error_code: {' '.join(code.split())}", file=sys.stderr)
    expires = body.get("local_expires_at")
    if isinstance(expires, str) and expires.strip():
        print(f"local_expires_at: {' '.join(expires.split())}", file=sys.stderr)
    link = body.get("payment_link")
    if isinstance(link, str) and link.strip():
        print(f"payment_link: {' '.join(link.split())}", file=sys.stderr)


def _cmd_install_local(args: argparse.Namespace, cfg_path: Path) -> int:
    cfg = load_config(cfg_path)
    token = cfg.resolved_cloud_token()
    if not token:
        print(
            "error: install-local requires a saved nilc_ API key or session token. "
            "Run `nilabs auth --email you@company.com --create-key`.",
            file=sys.stderr,
        )
        return 2
    dest = Path(args.dest).expanduser() if args.dest is not None else default_models_dir()
    pcc_models_dir = Path(args.pcc_models_dir).expanduser() if getattr(args, "pcc_models_dir", None) else None
    license_dest = Path(args.license_dest).expanduser() if getattr(args, "license_dest", None) else None
    client = NilabsClient(cfg.resolved_cloud_url(), execution="cloud", token=token, timeout_s=300.0)
    try:
        result = install_local_weights(
            client,
            dest,
            engine=args.engine,
            dry_run=args.dry_run,
            pcc_models_dir=pcc_models_dir,
            license_dest=license_dest,
        )
    except NilabsAPIError as exc:
        if exc.status == 403 or exc.body.get("error") == "local_not_entitled":
            _print_local_not_entitled(exc)
            return 1
        raise
    _print_json(result)
    if result.get("ok", True) and not args.dry_run:
        interactive = sys.stdin is not None and sys.stdin.isatty()
        offer = offer_schedule_at_install(
            schedule_updates=bool(getattr(args, "schedule_updates", False)),
            assume_yes=bool(getattr(args, "yes", False)),
            interactive=interactive,
        )
        if offer.get("enabled"):
            for path in offer["result"]["created"]:
                print(f"created: {path}", file=sys.stderr)
            print("Daily update check is on.", file=sys.stderr)
        elif interactive and not getattr(args, "yes", False):
            print("Daily update check stays off. Run `nilabs update --install-schedule` to turn it on.", file=sys.stderr)
    _print_renewal_reminder(cfg_path)
    return 0 if result.get("ok", True) else 2


def _run_options(args: argparse.Namespace, engine: str) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if engine == "corridor":
        if args.include_curb:
            options["include_curb"] = True
        if args.cad_standard:
            options["cad_standard"] = args.cad_standard
    adapter = getattr(args, "adapter", None)
    if adapter:
        options["adapter"] = adapter
    return options


def _local_client(cfg_path: Path, *, url: str | None, token: str | None, timeout_s: float = 60.0) -> NilabsClient:
    cfg = load_config(cfg_path)
    local_url = url or cfg.resolved_local_url()
    if not is_loopback_url(local_url):
        raise NilabsError(f"local execution requires a loopback URL; got {local_url!r}")
    return NilabsClient(
        local_url,
        execution="local",
        token=token or cfg.resolved_local_token(),
        timeout_s=timeout_s,
    )


def _cmd_run(args: argparse.Namespace, cfg_path: Path) -> int:
    cfg = load_config(cfg_path)
    engine = normalize_engine(args.engine)
    options = _run_options(args, engine)

    if args.local:
        client = NilabsClient(
            args.local_url or cfg.resolved_local_url(),
            execution="local",
            token=args.token or cfg.resolved_local_token(),
        )
    else:
        token = args.token or cfg.resolved_cloud_token()
        if not token:
            print(
                "error: cloud execution requires authentication. Run `nilabs auth --email <you@company.com>` or pass --token.",
                file=sys.stderr,
            )
            return 2
        client = NilabsClient(
            args.cloud_url or cfg.resolved_cloud_url(),
            execution="cloud",
            token=token,
        )

    res = client.run(
        engine,
        Path(args.input_file).expanduser(),
        Path(args.out).expanduser(),
        options=options or None,
        poll_s=args.poll_s,
        timeout_s=args.timeout_s,
    )
    _print_json(res.to_dict())
    return 0


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise NilabsError(f"cannot read {label}: {exc}") from exc
    if not isinstance(doc, dict):
        raise NilabsError(f"{label} must be a JSON object")
    return doc


def _load_qa_flags(path: Path | None) -> list[dict[str, Any]] | dict[str, Any] | None:
    if path is None:
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise NilabsError(f"cannot read qa_flags: {exc}") from exc
    if isinstance(doc, dict) or isinstance(doc, list):
        return doc
    raise NilabsError("qa_flags must be a JSON object or list")


def _cmd_local_adapt(args: argparse.Namespace, cfg_path: Path) -> int:
    if not args.local:
        print("error: local-adapt is local-only. Pass --local.", file=sys.stderr)
        return 2
    receipt = _load_json_object(Path(args.receipt).expanduser(), "receipt")
    extra: dict[str, Any] = {}
    for key in ("steps", "lr", "kl_weight", "min_margin_gain", "max_bg_kl_mean", "max_bg_kl_max", "max_bg_prob_shift", "scope", "seed", "device"):
        value = getattr(args, key, None)
        if value is not None:
            extra[key] = value
    client = _local_client(cfg_path, url=args.local_url, token=args.token, timeout_s=args.timeout_s)
    try:
        result = client.local_adapt(
            receipt=receipt,
            job_id=args.job_id,
            cloud_path=str(Path(args.cloud_path).expanduser()) if args.cloud_path else None,
            qa_flags=_load_qa_flags(Path(args.qa_flags).expanduser() if args.qa_flags else None),
            adapter_name=args.adapter_name,
            activate=not args.no_activate,
            job_type=args.engine,
            extra=extra or None,
        )
    except NilabsAPIError as exc:
        _print_json({"ok": False, "status": exc.status, "error": exc.message, "body": exc.body})
        return 1
    _print_json(result)
    return 0 if result.get("ok", True) is not False else 1


def _cmd_adapters(args: argparse.Namespace, cfg_path: Path) -> int:
    if not args.local:
        print("error: adapters listing is local-only. Pass --local.", file=sys.stderr)
        return 2
    client = _local_client(cfg_path, url=args.local_url, token=args.token, timeout_s=10.0)
    _print_json(client.list_adapters())
    return 0


def _cmd_onnx(args: argparse.Namespace) -> int:
    bundle = Path(args.dir).expanduser() if args.dir else default_onnx_dir()
    if args.onnx_cmd == "status":
        _print_json(onnx_status(default_models_dir()))
        return 0
    if args.onnx_cmd == "inspect":
        _print_json(inspect_onnx_bundle(bundle))
        return 0
    if args.onnx_cmd == "verify":
        _print_json(verify_onnx_bundle(bundle))
        return 0
    if args.onnx_cmd == "infer":
        if not args.input:
            print("error: onnx infer requires --input", file=sys.stderr)
            return 2
        _print_json(infer_onnx_bundle(bundle, Path(args.input).expanduser(), branch=args.branch))
        return 0
    return 2


def _print_renewal_reminder(cfg_path: Path | None = None) -> None:
    """Print one renewal line from the saved status file. Local read only."""
    try:
        path = cfg_path.expanduser().parent / "update-status.json" if cfg_path is not None else None
        line = renewal_reminder(read_update_status(path))
    except OSError:
        line = None
    if line:
        print(line, file=sys.stderr)


def _cmd_update(args: argparse.Namespace, cfg_path: Path) -> int:
    dest = Path(args.dest).expanduser() if args.dest else default_models_dir()
    status_path = cfg_path.expanduser().parent / "update-status.json"
    if args.install_schedule and args.remove_schedule:
        print("error: choose --install-schedule or --remove-schedule", file=sys.stderr)
        return 2
    if args.install_schedule:
        result = install_schedule()
        _print_json(result)
        for path in result["created"]:
            print(f"created: {path}", file=sys.stderr)
        return 0
    if args.remove_schedule:
        _print_json(remove_schedule())
        return 0
    if args.rollback:
        _print_json(rollback_update(dest, status_path=status_path))
        return 0

    cfg = load_config(cfg_path)
    token = cfg.resolved_cloud_token()
    if not token:
        print(
            "error: update requires a saved nilc_ API key or session token. "
            "Run `nilabs auth --email you@company.com --create-key`.",
            file=sys.stderr,
        )
        return 2
    engine = infer_engine(dest, args.engine)
    client = NilabsClient(cfg.resolved_cloud_url(), execution="cloud", token=token, timeout_s=300.0)
    pcc_models_dir = Path(args.pcc_models_dir).expanduser() if args.pcc_models_dir else None
    license_dest = Path(args.license_dest).expanduser() if args.license_dest else None
    if args.check:
        status = check_for_updates(client, dest, engine=engine, status_path=status_path)
        if args.json:
            _print_json(status)
        else:
            cur = status.get("current_version") or "none"
            avail = status.get("available_version") or "unknown"
            if status.get("local_entitled") is False:
                print("Model updates are not entitled for this license.")
            elif status.get("pending"):
                print("Update pending. The watermarked model bundle is still being prepared.")
            elif status.get("update_available"):
                print(f"New model available: {avail} (installed {cur}). Run `nilabs update`.")
            else:
                print(f"Model is up to date ({cur}).")
            container = status.get("container") or {}
            if container.get("in_use"):
                if container.get("update_available"):
                    print("New engine container available.")
                elif container.get("available_digest"):
                    print("Engine container is up to date.")
            if status.get("local_expires_at"):
                print(f"Updates included until {status['local_expires_at']}.")
        _print_renewal_reminder(cfg_path)
        return 0
    result = apply_update(
        client,
        dest,
        engine=engine,
        status_path=status_path,
        pcc_models_dir=pcc_models_dir,
        license_dest=license_dest,
    )
    if args.json:
        _print_json(result)
    else:
        status = result["status"]
        if status.get("local_entitled") is False:
            print("Model updates are not entitled for this license.")
            if status.get("local_expires_at"):
                print(f"local_expires_at: {status['local_expires_at']}")
            if status.get("payment_link"):
                print(f"payment_link: {status['payment_link']}")
        elif status.get("pending") or result.get("pending"):
            print("Update pending. The watermarked model bundle is still being prepared.")
        elif result.get("weights_updated"):
            print(f"Model updated to {status.get('current_version')}. The previous version stays on disk.")
        else:
            print(f"Model is up to date ({status.get('current_version') or 'none'}).")
        container = result.get("container")
        if isinstance(container, dict):
            if container.get("pulled"):
                print("Engine container updated.")
            elif container.get("error"):
                print(f"Engine container not updated: {container['error']}")
    _print_renewal_reminder(cfg_path)
    return 0 if result.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nilabs",
        description="NILabs (North Idaho Labs) CLI & MCP server for local air-gapped and optional cloud spatial-to-CAD processing.",
    )
    parser.add_argument("--version", action="version", version=f"nilabs {__version__}")
    parser.add_argument(
        "--config", type=Path, default=None, help=f"Config file path (default: {default_config_path()})"
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="Check local engine health and cloud account status")
    p_status.add_argument("--local", action="store_true", help="Check local engine only")
    p_status.add_argument("--cloud", action="store_true", help="Check cloud account only")

    p_auth = sub.add_parser(
        "auth", help="Authenticate for optional cloud runs (3 free runs via email OTP, or nilc_ API key)"
    )
    p_auth.add_argument("--email", help="Work email for 6-digit OTP sign-in")
    p_auth.add_argument("--code", help="6-digit verification code (omit to request a new code)")
    p_auth.add_argument(
        "--create-key",
        action="store_true",
        help="Mint and save a long-lived nilc_ API key (default 90 days) instead of a 12h session token",
    )
    p_auth.add_argument("--label", default="", help="Optional label for --create-key (e.g. 'workstation-agent')")
    p_auth.add_argument(
        "--ttl-days", type=int, default=90, help="Key lifetime in days for --create-key (1..365, default 90)"
    )
    p_auth.add_argument("--api-key", help="Provisioned nilc_... partner API key")

    p_cfg = sub.add_parser("config", help="Manage local URL, tokens, and human-only cloud MCP policy")
    cfg_sub = p_cfg.add_subparsers(dest="config_cmd", required=True)
    cfg_sub.add_parser("show", help="Show current configuration (tokens redacted)")
    p_cmcp = cfg_sub.add_parser(
        "set-cloud-mcp", help="Enable or disable cloud execution from MCP agents (default: false)"
    )
    p_cmcp.add_argument("value", choices=("true", "false"))
    p_sloc = cfg_sub.add_parser("set-local", help="Configure local engine URL and optional Bearer token")
    p_sloc.add_argument("url", help=f"Local API URL (e.g. {DEFAULT_LOCAL_URL})")
    p_sloc.add_argument("--token", default=None, help="Bearer token for local engine")

    p_run = sub.add_parser(
        "run", help="Run a spatial engine explicitly on --local or --cloud (never silently falls back)"
    )
    p_run.add_argument("engine", choices=ENGINE_CHOICES, help="Engine to run")
    p_run.add_argument(
        "input_file",
        help="Path to sensor file (.laz, .jpg/.tif, .dzt/.dt1/.rd3, .csv/.xyz/.tif)",
    )
    target_grp = p_run.add_mutually_exclusive_group(required=True)
    target_grp.add_argument("--local", action="store_true", help="Run strictly on the local air-gapped engine")
    target_grp.add_argument("--cloud", action="store_true", help="Run explicitly on the hosted NILabs cloud GPU worker")
    p_run.add_argument("--out", required=True, help="Output directory for deliverable ZIP and extracted DXF/QA/receipt")
    p_run.add_argument("--local-url", default=None, help=f"Override local URL (default: {DEFAULT_LOCAL_URL})")
    p_run.add_argument("--cloud-url", default=None, help=f"Override cloud URL (default: {DEFAULT_CLOUD_URL})")
    p_run.add_argument("--token", default=None, help="Override Bearer token")
    p_run.add_argument("--include-curb", action="store_true", help="Corridor only: include curb extraction")
    p_run.add_argument(
        "--cad-standard", choices=("nil", "ncs", "dot"), default=None, help="Corridor only: CAD layer standard"
    )
    p_run.add_argument(
        "--adapter",
        default=None,
        help="Corridor or canopy local-adapt adapter name, or 'none' to skip the active adapter",
    )
    p_run.add_argument("--poll-s", type=float, default=2.0, help="Job poll interval in seconds")
    p_run.add_argument("--timeout-s", type=float, default=3600.0, help="Max wait time in seconds")

    p_mcp = sub.add_parser("mcp", help="Run the stdio JSON-RPC 2.0 MCP server for local AI agents")
    p_mcp.add_argument("--poll-s", type=float, default=2.0, help="Job poll interval in seconds")

    p_local = sub.add_parser(
        "install-local",
        help="Download entitled air-gapped engine weights (one command, hash-verified)",
    )
    p_local.add_argument(
        "--dest",
        default=None,
        help="Directory for local weights (default: ~/.nilabs/models)",
    )
    p_local.add_argument(
        "--engine",
        choices=(*LOCAL_BUNDLE_ENGINES, "forestry"),
        default="all",
        help="Bundle to fetch (default: all)",
    )
    p_local.add_argument(
        "--pcc-models-dir",
        default=None,
        help="Destination directory for unpacked PointCloudCraft .nilm models (default: ~/.local/share/pointcloudcraft/models)",
    )
    p_local.add_argument(
        "--license-dest",
        default=None,
        help="Destination path for signed nilabs.lic (default: ~/.config/nilabs/nilabs.lic)",
    )
    p_local.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned artifacts and target paths without writing files",
    )

    p_local.add_argument(
        "--yes",
        action="store_true",
        help="Non-interactive install. Never turns on the daily update check",
    )
    p_local.add_argument(
        "--schedule-updates",
        action="store_true",
        help="Turn on the daily update check after install, without the prompt",
    )

    p_update = sub.add_parser(
        "update",
        help="Check for or install newer local model weights and the engine container",
    )
    p_update.add_argument("--engine", choices=(*LOCAL_BUNDLE_ENGINES, "forestry"), default=None,
                          help="Bundle to check (default: the engine of the installed bundle)")
    p_update.add_argument("--dest", default=None, help="Directory for local weights (default: ~/.nilabs/models)")
    p_update.add_argument("--check", action="store_true", help="Report available updates without installing")
    p_update.add_argument("--json", action="store_true", help="Print JSON")
    p_update.add_argument("--rollback", action="store_true", help="Point back to the version before the last update")
    p_update.add_argument("--install-schedule", action="store_true",
                          help="Turn on a daily `nilabs update --check` (opt-in)")
    p_update.add_argument("--remove-schedule", action="store_true", help="Turn off the daily update check")
    p_update.add_argument("--pcc-models-dir", default=None, help="PointCloudCraft models directory")
    p_update.add_argument("--license-dest", default=None, help="Path for nilabs.lic")

    p_doc = sub.add_parser("doctor", help="Verify local runtime, engine reachability, cloud auth, and agent skills")
    p_doc.add_argument("--no-network", action="store_true", help="Skip HTTP health/auth probes")

    p_watch = sub.add_parser(
        "watch", help="Watch an inbox folder for sensor files and auto-export DXF/QA deliverables to outbox"
    )
    p_watch.add_argument("engine", choices=ENGINE_CHOICES, help="Engine to run")
    p_watch.add_argument("inbox", help="Folder to watch for incoming sensor files")
    p_watch.add_argument("--out", required=True, help="Outbox folder for extracted deliverables")
    w_grp = p_watch.add_mutually_exclusive_group(required=True)
    w_grp.add_argument("--local", action="store_true", help="Run strictly on the local air-gapped engine")
    w_grp.add_argument("--cloud", action="store_true", help="Run explicitly on the hosted NILabs cloud GPU worker")
    p_watch.add_argument("--local-url", default=None, help=f"Override local URL (default: {DEFAULT_LOCAL_URL})")
    p_watch.add_argument("--cloud-url", default=None, help=f"Override cloud URL (default: {DEFAULT_CLOUD_URL})")
    p_watch.add_argument("--token", default=None, help="Override Bearer token")
    p_watch.add_argument("--include-curb", action="store_true", help="Corridor only: include curb extraction")
    p_watch.add_argument(
        "--cad-standard", choices=("nil", "ncs", "dot"), default=None, help="Corridor only: CAD layer standard"
    )
    p_watch.add_argument(
        "--adapter",
        default=None,
        help="Corridor or canopy local-adapt adapter name, or 'none' to skip the active adapter",
    )
    p_watch.add_argument("--interval-s", type=float, default=5.0, help="Folder scan interval in seconds")
    p_watch.add_argument("--once", action="store_true", help="Process current inbox files once and exit")
    p_watch.add_argument("--poll-s", type=float, default=2.0, help="Job poll interval in seconds")
    p_watch.add_argument("--timeout-s", type=float, default=3600.0, help="Max wait time per file in seconds")

    p_agent = sub.add_parser(
        "install-agent", help="Install NILabs SKILL.md and print MCP config for Claude Code, Cursor, or Antigravity"
    )
    p_agent.add_argument(
        "target",
        choices=(*AGENT_SKILL_TARGETS.keys(), "all"),
        default="all",
        nargs="?",
        help="Target agent host (default: all)",
    )
    p_agent.add_argument("--apply", action="store_true", help="Write SKILL.md files (dry-run by default)")

    p_adapt = sub.add_parser(
        "local-adapt",
        help="Run zero-cloud 1-click local adaptation from PointCloudCraft QA receipts",
    )
    p_adapt.add_argument("--local", action="store_true", required=True, help="Required: adaptation never leaves this machine")
    p_adapt.add_argument("--receipt", required=True, help="Path to PointCloudCraft receipt.json with A/R decisions")
    p_adapt.add_argument("--qa-flags", default=None, help="Optional qa_flags.json with world XYZ for reviewed features")
    p_adapt.add_argument("--job-id", default=None, help="Completed local job id whose cloud is still on disk")
    p_adapt.add_argument("--cloud-path", default=None, help="Local .las/.laz path when adapting without a job id")
    p_adapt.add_argument("--engine", choices=("corridor", "canopy", "forestry"), default=None, help="Adapter family")
    p_adapt.add_argument("--adapter-name", default=None, help="Adapter identifier written by the local engine")
    p_adapt.add_argument("--no-activate", action="store_true", help="Write the adapter without making it active")
    p_adapt.add_argument("--local-url", default=None, help=f"Override local URL (default: {DEFAULT_LOCAL_URL})")
    p_adapt.add_argument("--token", default=None, help="Override local Bearer token")
    p_adapt.add_argument("--timeout-s", type=float, default=600.0, help="Max wait time in seconds")
    p_adapt.add_argument("--scope", choices=("head", "head_and_last"), default=None)
    p_adapt.add_argument("--steps", type=int, default=None)
    p_adapt.add_argument("--lr", type=float, default=None)
    p_adapt.add_argument("--kl-weight", type=float, default=None)
    p_adapt.add_argument("--min-margin-gain", type=float, default=None)
    p_adapt.add_argument("--max-bg-kl-mean", type=float, default=None)
    p_adapt.add_argument("--max-bg-kl-max", type=float, default=None)
    p_adapt.add_argument("--max-bg-prob-shift", type=float, default=None)
    p_adapt.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None)
    p_adapt.add_argument("--seed", type=int, default=None)

    p_adapters = sub.add_parser("adapters", help="List local corridor and canopy adapters")
    p_adapters.add_argument("--local", action="store_true", required=True, help="Required: adapters stay on the local engine")
    p_adapters.add_argument("--local-url", default=None, help=f"Override local URL (default: {DEFAULT_LOCAL_URL})")
    p_adapters.add_argument("--token", default=None, help="Override local Bearer token")

    p_onnx = sub.add_parser("onnx", help="Inspect, verify, or run corridor ONNX graphs without Docker")
    onnx_sub = p_onnx.add_subparsers(dest="onnx_cmd", required=True)
    onnx_sub.add_parser("status", help="Report ONNX runtime availability and installed bundle hashes")
    p_onnx_inspect = onnx_sub.add_parser("inspect", help="Validate model-manifest.json and ONNX SHA-256 hashes")
    p_onnx_inspect.add_argument("--dir", default=None, help="ONNX bundle directory (default: ~/.nilabs/models/onnx)")
    p_onnx_verify = onnx_sub.add_parser("verify", help="Inspect hashes and load ONNX Runtime sessions when installed")
    p_onnx_verify.add_argument("--dir", default=None, help="ONNX bundle directory (default: ~/.nilabs/models/onnx)")
    p_onnx_infer = onnx_sub.add_parser("infer", help="Run CPU ONNX inference on one BEV tile (.npy or .json)")
    p_onnx_infer.add_argument("--dir", default=None, help="ONNX bundle directory (default: ~/.nilabs/models/onnx)")
    p_onnx_infer.add_argument("--input", required=True, help="BEV tile as .npy or JSON float array")
    p_onnx_infer.add_argument("--branch", choices=("both", "ground", "vert"), default="both")

    return parser


def _cmd_watch(args: argparse.Namespace, cfg_path: Path) -> int:
    cfg = load_config(cfg_path)
    engine = normalize_engine(args.engine)
    options = _run_options(args, engine)
    if args.local:
        client = NilabsClient(
            args.local_url or cfg.resolved_local_url(),
            execution="local",
            token=args.token or cfg.resolved_local_token(),
        )
    else:
        token = args.token or cfg.resolved_cloud_token()
        if not token:
            print(
                "error: cloud watch requires authentication. Run `nilabs auth --email <you@company.com> --create-key` or pass --token.",
                file=sys.stderr,
            )
            return 2
        client = NilabsClient(args.cloud_url or cfg.resolved_cloud_url(), execution="cloud", token=token)
    watch_folder(
        engine,
        Path(args.inbox).expanduser(),
        Path(args.out).expanduser(),
        client,
        options=options or None,
        interval_s=args.interval_s,
        once=args.once,
        poll_s=args.poll_s,
        timeout_s=args.timeout_s,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg_path = args.config or default_config_path()
    if args.cmd not in ("update", "install-local", "mcp"):
        _print_renewal_reminder(cfg_path)
    try:
        if args.cmd == "status":
            return _cmd_status(args, cfg_path)
        if args.cmd == "auth":
            return _cmd_auth(args, cfg_path)
        if args.cmd == "config":
            return _cmd_config(args, cfg_path)
        if args.cmd == "install-local":
            return _cmd_install_local(args, cfg_path)
        if args.cmd == "update":
            return _cmd_update(args, cfg_path)
        if args.cmd == "run":
            return _cmd_run(args, cfg_path)
        if args.cmd == "mcp":
            return serve_stdio(config_path=cfg_path, poll_s=args.poll_s)
        if args.cmd == "doctor":
            _print_json(run_doctor(cfg_path, check_local=not args.no_network, check_cloud=not args.no_network))
            return 0
        if args.cmd == "watch":
            return _cmd_watch(args, cfg_path)
        if args.cmd == "install-agent":
            _print_json(install_agent(args.target, apply=args.apply))
            return 0
        if args.cmd == "local-adapt":
            return _cmd_local_adapt(args, cfg_path)
        if args.cmd == "adapters":
            return _cmd_adapters(args, cfg_path)
        if args.cmd == "onnx":
            return _cmd_onnx(args)
    except (NilabsError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
