"""Tests for the NILabs (`nilabs`) thin CLI, client, and stdio MCP server."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from nilabs.cli import main as cli_main
from nilabs.client import NilabsError, extract_deliverable, normalize_engine
from nilabs.config import NilabsConfig, load_config, save_config
from nilabs.mcp_server import handle_rpc_message, serve_stdio


def _start_stub_server(
    token: str, zip_bytes: bytes, receipt: dict[str, Any]
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    jobs: dict[str, dict[str, Any]] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _auth_ok(self) -> bool:
            return self.headers.get("Authorization") == f"Bearer {token}"

        def do_GET(self) -> None:
            if self.path == "/api/corridor/health":
                self._send(200, {"ok": True, "mode": "local", "engines": ["corridor", "thermal_pv", "gpr", "sonar"]})
                return
            if not self._auth_ok():
                self._send(401, {"error": "unauthorized"})
                return
            if self.path == "/api/corridor/me":
                self._send(200, {"email": "local", "used_runs": 0, "remaining_runs": None})
                return
            if self.path.startswith("/api/corridor/jobs/"):
                jid = self.path.split("/")[-1]
                host, port = self.server.server_address[:2]
                self._send(
                    200,
                    {
                        "job_id": jid,
                        "state": "finished",
                        "download_url": f"http://{host}:{port}/api/corridor/downloads/{jid}/out.zip",
                        "receipt": receipt,
                    },
                )
                return
            if self.path.startswith("/api/corridor/downloads/"):
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(zip_bytes)))
                self.end_headers()
                self.wfile.write(zip_bytes)
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._auth_ok():
                self._send(401, {"error": "unauthorized"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/api/corridor/jobs":
                jid = "a1b2c3d4e5f6070809101112"
                jobs[jid] = body
                host, port = self.server.server_address[:2]
                self._send(
                    201,
                    {
                        "job_id": jid,
                        "upload_url": f"http://{host}:{port}/api/corridor/uploads/{jid}/{body['filename']}",
                        "headers": {"Content-Type": "application/octet-stream"},
                    },
                )
                return
            if self.path.endswith("/start"):
                jid = self.path.split("/")[-2]
                self._send(200, {"job_id": jid, "state": "queued", "remaining_runs": None})
                return
            self._send(404, {"error": "not found"})

        def do_PUT(self) -> None:
            if not self._auth_ok():
                self._send(401, {"error": "unauthorized"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self._send(200, {"ok": True, "size_bytes": length})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    host, port = srv.server_address[:2]
    return srv, t, f"http://{host}:{port}/api/corridor"


def _make_deliverable_zip(receipt: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("sample.dxf", "0\nEOF\n")
        zf.writestr("sample-qa.html", "<html><body>QA</body></html>")
        zf.writestr("receipt.json", json.dumps(receipt, indent=2))
    return buf.getvalue()


def test_engine_aliases_and_config_permissions(tmp_path: Path) -> None:
    assert normalize_engine("bathy") == "sonar"
    assert normalize_engine("thermal-pv") == "thermal_pv"
    assert normalize_engine("laz") == "corridor"
    with pytest.raises(ValueError):
        normalize_engine("unknown_engine")

    cfg_path = tmp_path / "config.json"
    cfg = NilabsConfig(local_token="secret-local-tok")
    save_config(cfg, cfg_path)
    mode = stat.S_IMODE(os.stat(cfg_path).st_mode)
    assert mode == 0o600
    loaded = load_config(cfg_path)
    assert loaded.allow_cloud_mcp is False
    assert loaded.local_token == "secret-local-tok"


def test_cli_requires_explicit_target_and_never_silently_falls_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "config.json"
    sample = tmp_path / "road.laz"
    sample.write_bytes(b"LAZ-DATA")
    out_dir = tmp_path / "out"

    # Missing --local / --cloud must exit 2
    with pytest.raises(SystemExit) as exc:
        cli_main(["--config", str(cfg_path), "run", "corridor", str(sample), "--out", str(out_dir)])
    assert exc.value.code == 2

    # Unreachable local server must fail (never fall back to cloud even if cloud_token is set)
    save_config(NilabsConfig(local_url="http://127.0.0.1:1/api/corridor", cloud_token="nilc_live_token"), cfg_path)
    rc = cli_main(["--config", str(cfg_path), "run", "corridor", str(sample), "--local", "--out", str(out_dir)])
    assert rc == 1
    assert "cannot reach local API" in capsys.readouterr().err


def test_mcp_cloud_gate_blocks_by_default_and_local_roundtrip_works(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    sample = tmp_path / "harbor.csv"
    sample.write_text("x,y,z\n500000,5200000,-8.1\n", encoding="utf-8")
    in_sha = hashlib.sha256(sample.read_bytes()).hexdigest()
    receipt = {
        "schema": "nilabs-receipt/v1",
        "status": "ok",
        "execution": "local",
        "job_type": "sonar",
        "input_sha256": in_sha,
        "artifacts": [{"path": "sample.dxf", "size_bytes": 6}],
        "refusals": [],
        "caveat": "Bathymetric cleaning and drafting aid only — not a certified hydrographic survey.",
    }
    zip_bytes = _make_deliverable_zip(receipt)
    srv, thread, base_url = _start_stub_server("local-tok-999", zip_bytes, receipt)
    try:
        save_config(
            NilabsConfig(local_url=base_url, local_token="local-tok-999", cloud_token="nilc_fake_1234567890123456"),
            cfg_path,
        )

        # 1. MCP initialize & tools/list
        init_resp = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, config_path=cfg_path)
        assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "nilabs"

        list_resp = handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, config_path=cfg_path)
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}  # type: ignore[index]
        assert tool_names == {
            "nilabs_status",
            "nilabs_run_local",
            "nilabs_run_cloud",
            "nilabs_read_receipt",
            "nilabs_local_adapt",
            "nilabs_list_adapters",
            "nilabs_onnx_status",
            "nilabs_onnx_infer",
            "nilabs_update_status",
        }

        # 2. Prompt-injection protection: nilabs_run_cloud MUST be refused when allow_cloud_mcp=False
        cloud_call = handle_rpc_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "nilabs_run_cloud",
                    "arguments": {"engine": "sonar", "input_path": str(sample), "out_dir": str(tmp_path / "cloud_out")},
                },
            },
            config_path=cfg_path,
        )
        assert cloud_call is not None and cloud_call["result"]["isError"] is True
        cloud_payload = json.loads(cloud_call["result"]["content"][0]["text"])
        assert cloud_payload["code"] == "cloud_mcp_disabled"

        # 3. nilabs_run_local succeeds end-to-end (including bathy -> sonar alias)
        local_out = tmp_path / "local_out"
        local_call = handle_rpc_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "nilabs_run_local",
                    "arguments": {"engine": "bathy", "input_path": str(sample), "out_dir": str(local_out)},
                },
            },
            config_path=cfg_path,
            poll_s=0.01,
        )
        assert local_call is not None and local_call["result"]["isError"] is False
        local_payload = json.loads(local_call["result"]["content"][0]["text"])
        assert local_payload["execution"] == "local"
        assert local_payload["engine"] == "sonar"
        assert local_payload["receipt"]["input_sha256"] == in_sha
        assert Path(local_payload["artifacts"]["dxf"]).is_file()

        # 4. nilabs_read_receipt works via stdio loop
        stdio_in = io.StringIO(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "nilabs_read_receipt", "arguments": {"path": str(local_out)}},
                }
            )
            + "\n"
        )
        stdio_out = io.StringIO()
        assert serve_stdio(stdio_in, stdio_out, config_path=cfg_path) == 0
        rpc_out = json.loads(stdio_out.getvalue().strip())
        assert rpc_out["result"]["isError"] is False
        assert json.loads(rpc_out["result"]["content"][0]["text"])["input_sha256"] == in_sha
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)


def test_zip_slip_rejected(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    with pytest.raises(NilabsError, match="unsafe path"):
        extract_deliverable(bad_zip, tmp_path / "extract")


def test_read_receipt_blocks_arbitrary_json_and_wrong_schema(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    save_config(NilabsConfig(cloud_token="nilc_super_secret_token"), cfg_path)

    # Attempting to read config.json via nilabs_read_receipt MUST fail
    resp = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "nilabs_read_receipt", "arguments": {"path": str(cfg_path)}},
        },
        config_path=cfg_path,
    )
    assert resp is not None and resp["result"]["isError"] is True
    assert "nilc_super_secret_token" not in resp["result"]["content"][0]["text"]

    # Even a file named receipt.json with wrong schema MUST fail
    fake_receipt = tmp_path / "receipt.json"
    fake_receipt.write_text(json.dumps({"schema": "other/v1", "secret": "leak"}), encoding="utf-8")
    resp2 = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "nilabs_read_receipt", "arguments": {"path": str(fake_receipt)}},
        },
        config_path=cfg_path,
    )
    assert resp2 is not None and resp2["result"]["isError"] is True
    assert "leak" not in resp2["result"]["content"][0]["text"]


def test_config_string_false_fails_closed_and_mcp_survives_errors(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"allow_cloud_mcp": "false"}), encoding="utf-8")
    assert load_config(cfg_path).allow_cloud_mcp is False

    # Non-loopback local_url must be refused by nilabs_run_local
    save_config(NilabsConfig(local_url="https://remote.example/api/corridor"), cfg_path)
    sample = tmp_path / "x.csv"
    sample.write_text("x,y,z\n1,2,3\n", encoding="utf-8")
    resp_remote = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "nilabs_run_local",
                "arguments": {"engine": "sonar", "input_path": str(sample), "out_dir": str(tmp_path / "o")},
            },
        },
        config_path=cfg_path,
    )
    assert resp_remote is not None and resp_remote["result"]["isError"] is True
    assert json.loads(resp_remote["result"]["content"][0]["text"])["code"] == "non_loopback_local_url"

    # Corrupt config + malformed params + non-dict + parse error + notification do not crash serve_stdio
    cfg_path.write_text("{corrupt json", encoding="utf-8")
    lines = (
        "\n".join(
            [
                "{bad",
                "[1, 2, 3]",
                json.dumps({"jsonrpc": "2.0", "method": "ping"}),  # notification (no id) -> no response
                json.dumps({"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": "not-a-dict"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 21,
                        "method": "tools/call",
                        "params": {"name": "nilabs_status", "arguments": {}},
                    }
                ),
            ]
        )
        + "\n"
    )
    out_buf = io.StringIO()
    assert serve_stdio(io.StringIO(lines), out_buf, config_path=cfg_path) == 0
    responses = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert [r.get("id") for r in responses] == [None, None, 20, 21]
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["error"]["code"] == -32600
    assert responses[2]["error"]["code"] == -32602
    assert responses[3]["result"]["isError"] is True


def test_cross_origin_redirect_strips_auth_and_blocks_file_scheme(tmp_path: Path) -> None:
    from nilabs.client import NilabsClient

    seen_auth: list[str | None] = []

    class TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            seen_auth.append(self.headers.get("Authorization"))
            raw = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    target_srv = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    target_t = threading.Thread(target=target_srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    target_t.start()
    _, t_port = target_srv.server_address[:2]

    class RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{t_port}/landed")
            self.end_headers()

    redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    redir_t = threading.Thread(target=redir_srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    redir_t.start()
    _, r_port = redir_srv.server_address[:2]

    try:
        client = NilabsClient(f"http://127.0.0.1:{r_port}/api/corridor", execution="cloud", token="secret-bearer-xyz")
        res = client.me()
        assert res["ok"] is True
        assert seen_auth == [None]  # Authorization stripped across port/origin boundary

        # file:// scheme must be rejected
        with pytest.raises(NilabsError, match="unsafe or unsupported"):
            client._download_file("file:///etc/passwd", tmp_path / "p.zip")

        # local execution must refuse off-box upload_url / download_url
        local_client = NilabsClient(f"http://127.0.0.1:{r_port}/api/corridor", execution="local")
        sample = tmp_path / "x.csv"
        sample.write_bytes(b"1,2,3\n")
        with pytest.raises(NilabsError, match="off-box"):
            local_client._upload_file("https://evil.example/upload", sample)
        with pytest.raises(NilabsError, match="off-box"):
            local_client._download_file("https://evil.example/dl.zip", tmp_path / "p.zip")
    finally:
        redir_srv.shutdown()
        redir_srv.server_close()
        redir_t.join(timeout=3.0)
        target_srv.shutdown()
        target_srv.server_close()
        target_t.join(timeout=3.0)


def test_auth_create_key_saves_long_lived_api_key(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    class AuthHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/api/corridor/verify":
                self._send(200, {"email": body["email"], "token": "sess_tok_1234567890123456", "remaining_runs": 3})
                return
            if self.path == "/api/corridor/keys":
                assert self.headers.get("Authorization") == "Bearer sess_tok_1234567890123456"
                self._send(
                    201,
                    {
                        "key_id": "a1b2c3d4e5f6",
                        "api_key": "nilc_long_lived_agent_key_123456",
                        "label": body.get("label", ""),
                        "expires_at": "2027-03-21T00:00:00Z",
                    },
                )
                return
            self._send(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), AuthHandler)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    _, port = srv.server_address[:2]
    try:
        cfg_path = tmp_path / "config.json"
        save_config(NilabsConfig(cloud_url=f"http://127.0.0.1:{port}/api/corridor"), cfg_path)
        rc = cli_main(
            [
                "--config",
                str(cfg_path),
                "auth",
                "--email",
                "agent@example.com",
                "--code",
                "123456",
                "--create-key",
                "--label",
                "workstation",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["mode"] == "api_key" and out["key_id"] == "a1b2c3d4e5f6"
        assert load_config(cfg_path).cloud_token == "nilc_long_lived_agent_key_123456"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3.0)
