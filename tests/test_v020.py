"""Tests for nilabs 0.2.0: canopy/forestry, local-adapt, and ONNX support."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from nilabs import __version__
from nilabs.cli import main as cli_main
from nilabs.client import NilabsClient, NilabsError, extract_deliverable, normalize_engine
from nilabs.config import NilabsConfig, save_config
from nilabs.mcp_server import handle_rpc_message
from nilabs.onnx_support import inspect_onnx_bundle, onnxruntime_available
from nilabs.watch import ENGINE_EXTENSIONS


def test_version_is_020() -> None:
    assert __version__ == "0.2.1"


def test_canopy_aliases_and_watch_extensions() -> None:
    assert normalize_engine("canopy") == "canopy"
    assert normalize_engine("forestry") == "canopy"
    assert normalize_engine("canopylift-3d") == "canopy"
    assert normalize_engine("CanopyLift3D") == "canopy"
    assert ENGINE_EXTENSIONS["canopy"] == (".las", ".laz")
    assert normalize_engine("bathy") == "sonar"
    assert normalize_engine("laz") == "corridor"


def _canopy_zip(receipt: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("trees.gpkg", b"GPKG")
        zf.writestr("trees.csv", "tree_id,x,y\n1,0,0\n")
        zf.writestr("trees.json", json.dumps({"schema": "nilabs-canopy-trees/v1", "n": 1}))
        zf.writestr("canopy_trees.dxf", "0\nEOF\n")
        zf.writestr("canopy_segmented.las", b"LAS")
        zf.writestr("qa_flags.json", json.dumps({"flagged": []}))
        zf.writestr("summary.txt", "1 tree\n")
        zf.writestr("receipt.json", json.dumps(receipt))
    return buf.getvalue()


def test_extract_canopy_deliverable(tmp_path: Path) -> None:
    receipt = {"schema": "nilabs-receipt/v1", "status": "ok", "job_type": "canopy"}
    zip_path = tmp_path / "canopy.zip"
    zip_path.write_bytes(_canopy_zip(receipt))
    artifacts, parsed = extract_deliverable(zip_path, tmp_path / "out")
    assert parsed is not None and parsed["job_type"] == "canopy"
    assert artifacts["gpkg"] and Path(artifacts["gpkg"]).is_file()
    assert artifacts["csv"] and Path(artifacts["csv"]).is_file()
    assert artifacts["las"] and Path(artifacts["las"]).is_file()
    assert artifacts["trees_json"] and Path(artifacts["trees_json"]).is_file()
    assert artifacts["dxf"] and Path(artifacts["dxf"]).is_file()
    assert artifacts["qa_flags"] and Path(artifacts["qa_flags"]).is_file()


def _start_engine_server(token: str) -> tuple[ThreadingHTTPServer, threading.Thread, str, dict[str, Any]]:
    state: dict[str, Any] = {"jobs": {}, "adapt_calls": [], "adapters": []}
    receipt = {
        "schema": "nilabs-receipt/v1",
        "status": "ok",
        "execution": "local",
        "job_type": "canopy",
        "input_sha256": "a" * 64,
        "artifacts": [],
        "refusals": [],
    }
    zip_bytes = _canopy_zip(receipt)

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
                self._send(
                    200,
                    {
                        "ok": True,
                        "mode": "local",
                        "engines": ["corridor", "canopy", "thermal_pv", "gpr", "sonar"],
                    },
                )
                return
            if not self._auth_ok():
                self._send(401, {"error": "unauthorized"})
                return
            if self.path == "/api/corridor/adapters":
                self._send(200, {"active": None, "canopy_active": "stand-a.canopy.adapt.json", "adapters": state["adapters"]})
                return
            if self.path.startswith("/api/corridor/jobs/"):
                jid = self.path.split("/")[-1]
                host, port = self.server.server_address[:2]
                job = state["jobs"].get(jid, {})
                self._send(
                    200,
                    {
                        "job_id": jid,
                        "state": "finished",
                        "job_type": job.get("job_type", "canopy"),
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
                jid = "b1b2c3d4e5f6070809101112"
                state["jobs"][jid] = body
                host, port = self.server.server_address[:2]
                self._send(
                    201,
                    {
                        "job_id": jid,
                        "upload_url": f"http://{host}:{port}/api/corridor/uploads/{jid}/{body['filename']}",
                    },
                )
                return
            if self.path.endswith("/start"):
                jid = self.path.split("/")[-2]
                self._send(200, {"job_id": jid, "state": "queued"})
                return
            if self.path == "/api/corridor/adapt":
                state["adapt_calls"].append(body)
                name = body.get("adapter_name") or "canopy-adapt-test"
                fname = f"{name}.canopy.adapt.json" if body.get("job_type") == "canopy" else f"{name}.adapt.pt"
                state["adapters"] = [fname]
                self._send(
                    200,
                    {
                        "ok": True,
                        "promoted": True,
                        "adapter_id": name,
                        "adapter_file": fname,
                        "active": body.get("activate", True),
                    },
                )
                return
            self._send(404, {"error": "not found"})

        def do_PUT(self) -> None:
            if not self._auth_ok():
                self._send(401, {"error": "unauthorized"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self._send(200, {"ok": True})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    host, port = srv.server_address[:2]
    return srv, thread, f"http://{host}:{port}/api/corridor", state


def test_cli_forestry_run_and_local_adapt(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    token = "local-tok-canopy"
    srv, thread, base_url, state = _start_engine_server(token)
    try:
        cfg_path = tmp_path / "config.json"
        save_config(NilabsConfig(local_url=base_url, local_token=token), cfg_path)
        sample = tmp_path / "stand.laz"
        sample.write_bytes(b"LAZ-STAND")
        out_dir = tmp_path / "out"
        rc = cli_main(
            ["--config", str(cfg_path), "run", "forestry", str(sample), "--local", "--out", str(out_dir), "--poll-s", "0.01"]
        )
        captured = capsys.readouterr()
        assert rc == 0, captured.err
        payload = json.loads(captured.out)
        assert payload["engine"] == "canopy"
        assert payload["execution"] == "local"
        assert Path(payload["artifacts"]["gpkg"]).is_file()
        assert state["jobs"]["b1b2c3d4e5f6070809101112"]["job_type"] == "canopy"

        receipt_path = tmp_path / "receipt.json"
        receipt_path.write_text(
            json.dumps({"tool": "PointCloudCraft", "qa_decisions": [{"id": "QA-1", "status": "Accepted"}]}),
            encoding="utf-8",
        )
        rc_adapt = cli_main(
            [
                "--config",
                str(cfg_path),
                "local-adapt",
                "--local",
                "--engine",
                "canopy",
                "--job-id",
                "b1b2c3d4e5f6070809101112",
                "--receipt",
                str(receipt_path),
                "--adapter-name",
                "stand-a",
            ]
        )
        adapt_out = json.loads(capsys.readouterr().out)
        assert rc_adapt == 0
        assert adapt_out["promoted"] is True
        assert state["adapt_calls"][0]["job_type"] == "canopy"

        rc_list = cli_main(["--config", str(cfg_path), "adapters", "--local"])
        listed = json.loads(capsys.readouterr().out)
        assert rc_list == 0
        assert "stand-a.canopy.adapt.json" in listed["adapters"]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)


def test_local_adapt_refuses_cloud_and_non_loopback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = tmp_path / "config.json"
    save_config(NilabsConfig(local_url="https://remote.example/api/corridor"), cfg_path)
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as missing_local:
        cli_main(["--config", str(cfg_path), "local-adapt", "--receipt", str(receipt)])
    assert missing_local.value.code == 2
    rc2 = cli_main(
        ["--config", str(cfg_path), "local-adapt", "--local", "--receipt", str(receipt), "--cloud-path", str(receipt)]
    )
    assert rc2 == 1
    assert "loopback" in capsys.readouterr().err

    client = NilabsClient("https://northidaholabs.com/api/corridor", execution="cloud", token="x")
    with pytest.raises(NilabsError, match="local-only"):
        client.local_adapt(receipt={"ok": True}, job_id="abcd1234abcd1234")


def test_mcp_canopy_and_adapt_tools(tmp_path: Path) -> None:
    token = "local-tok-mcp"
    srv, thread, base_url, _state = _start_engine_server(token)
    try:
        cfg_path = tmp_path / "config.json"
        save_config(NilabsConfig(local_url=base_url, local_token=token), cfg_path)
        sample = tmp_path / "stand.laz"
        sample.write_bytes(b"LAZ")
        call = handle_rpc_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "nilabs_run_local",
                    "arguments": {
                        "engine": "canopylift-3d",
                        "input_path": str(sample),
                        "out_dir": str(tmp_path / "mcp_out"),
                    },
                },
            },
            config_path=cfg_path,
            poll_s=0.01,
        )
        assert call is not None and call["result"]["isError"] is False
        payload = json.loads(call["result"]["content"][0]["text"])
        assert payload["engine"] == "canopy"

        receipt_path = tmp_path / "receipt.json"
        receipt_path.write_text(json.dumps({"qa_decisions": []}), encoding="utf-8")
        adapt = handle_rpc_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "nilabs_local_adapt",
                    "arguments": {
                        "receipt_path": str(receipt_path),
                        "job_id": "b1b2c3d4e5f6070809101112",
                        "engine": "canopy",
                    },
                },
            },
            config_path=cfg_path,
        )
        assert adapt is not None and adapt["result"]["isError"] is False
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)


def _write_onnx_bundle(root: Path, *, version: str = "v6.2") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    ground = b"ground-onnx-bytes"
    vert = b"vert-onnx-bytes"
    (root / "corridor-ground.onnx").write_bytes(ground)
    (root / "corridor-vert.onnx").write_bytes(vert)
    manifest = {
        "schema": "nilabs-corridor-onnx/v1",
        "version": version,
        "arch": "decoupled-v1",
        "opset": 17,
        "source_pt_sha256": "b" * 64,
        "ground_onnx": "corridor-ground.onnx",
        "ground_sha256": hashlib.sha256(ground).hexdigest(),
        "ground_size_bytes": len(ground),
        "ground_in_channels": 15,
        "ground_outputs": 6,
        "vert_onnx": "corridor-vert.onnx",
        "vert_sha256": hashlib.sha256(vert).hexdigest(),
        "vert_size_bytes": len(vert),
        "vert_in_channels": 15,
        "vert_outputs": 6,
        "tile": 256,
        "stride": 192,
        "margin": 32,
        "cell_m": 0.1,
        "include_rgb": False,
        "include_phys": False,
        "include_intensity_mask": False,
        "multiclass": True,
        "ground_classes": ["other", "road", "paint", "sidewalk", "crosswalk", "median"],
        "vert_classes": ["pole", "sign", "signal", "fence_barrier", "building", "vegetation"],
    }
    (root / "model-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_onnx_inspect_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle = _write_onnx_bundle(tmp_path / "onnx")
    report = inspect_onnx_bundle(bundle)
    assert report["ok"] is True
    assert report["matches_current_corridor_model"] is True
    assert report["zero_docker"] is True
    rc = cli_main(["onnx", "inspect", "--dir", str(bundle)])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["version"] == "v6.2"

    (bundle / "corridor-ground.onnx").write_bytes(b"tampered")
    with pytest.raises(NilabsError, match="mismatch"):
        inspect_onnx_bundle(bundle)


def test_onnx_infer_requires_runtime_or_runs(tmp_path: Path) -> None:
    bundle = _write_onnx_bundle(tmp_path / "onnx")
    tile = tmp_path / "tile.json"
    tile.write_text("[]", encoding="utf-8")
    if not onnxruntime_available():
        rc = cli_main(["onnx", "infer", "--dir", str(bundle), "--input", str(tile)])
        assert rc == 1
    else:
        pytest.skip("real ONNX graphs are not part of this stdlib fixture")


def test_existing_corridor_cli_still_requires_explicit_target(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    sample = tmp_path / "road.laz"
    sample.write_bytes(b"LAZ")
    with pytest.raises(SystemExit) as exc:
        cli_main(["--config", str(cfg_path), "run", "corridor", str(sample), "--out", str(tmp_path / "out")])
    assert exc.value.code == 2


def test_doctor_reports_020_engines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["--config", str(tmp_path / "config.json"), "doctor", "--no-network"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["nilabs_version"] == "0.2.1"
    assert "canopy" in payload["engines"]
    assert payload["current_corridor_model"] == "prod-v6.2-multiclass"
    assert payload["onnx"]["zero_docker"] is True
