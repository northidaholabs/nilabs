"""Tests for `nilabs install-local` and local entitlement / weight reporting."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from nilabs.cli import main
from nilabs.client import NilabsError
from nilabs.config import NilabsConfig, save_config
from nilabs.doctor import run_doctor
from nilabs.local_install import install_local_weights, plan_local_install

PAYLOAD = b"nilabs-corridor-weights-v1\n"
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()
EXPIRES = "2027-12-21T23:22:00Z"
TOKEN = "nilc_test_key_123"


class _State:
    def __init__(self) -> None:
        self.bundle_status = 200
        self.bundle_body: dict[str, Any] = {}
        self.me_body: dict[str, Any] = {
            "email": "tech@example.com",
            "local_entitled": True,
            "local_expires_at": EXPIRES,
            "remaining_runs": 3,
        }
        self.files: dict[str, bytes] = {}
        self.bundle_auth: list[str | None] = []
        self.artifact_auth: list[str | None] = []
        self.artifact_hits = 0
        self.bundle_paths: list[str] = []


def _start_server(state: _State) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/api/corridor/local-bundle":
                state.bundle_paths.append(self.path)
                state.bundle_auth.append(self.headers.get("Authorization"))
                self._send_json(state.bundle_status, state.bundle_body)
                return
            if parsed.path == "/api/corridor/me":
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    self._send_json(401, {"error": "unauthorized"})
                    return
                self._send_json(200, state.me_body)
                return
            if parsed.path.startswith("/weights/"):
                state.artifact_hits += 1
                state.artifact_auth.append(self.headers.get("Authorization"))
                body = state.files.get(parsed.path, b"")
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    _host, port = srv.server_address[:2]
    return srv, thread, f"http://127.0.0.1:{port}"


def _stop(srv: ThreadingHTTPServer, thread: threading.Thread) -> None:
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=3.0)


def _artifact(base: str, **overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "engine": "corridor",
        "kind": "model",
        "version": "1.0.0",
        "filename": "model.pt",
        "url": f"{base}/weights/model.pt",
        "sha256": PAYLOAD_SHA,
        "size_bytes": len(PAYLOAD),
    }
    doc.update(overrides)
    return doc


def _bundle(base: str, artifacts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "local_entitled": True,
        "local_expires_at": EXPIRES,
        "expires_in_seconds": 900,
        "artifacts": artifacts if artifacts is not None else [_artifact(base)],
    }


def _write_config(tmp_path: Path, base: str) -> Path:
    cfg_path = tmp_path / "config.json"
    save_config(
        NilabsConfig(cloud_url=f"{base}/api/corridor", cloud_token=TOKEN),
        cfg_path,
    )
    return cfg_path


def _leftover_temps(dest: Path) -> list[Path]:
    if not dest.exists():
        return []
    return [p for p in dest.rglob("*") if ".partial" in p.name or ".tmp" in p.name or p.name.startswith(".")]


@contextmanager
def _server(state: _State) -> Any:
    srv, thread, base = _start_server(state)
    try:
        yield base
    finally:
        _stop(srv, thread)


def test_install_local_happy_path_verifies_and_prints_launch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = _State()
    with _server(state) as base:
        state.files["/weights/model.pt"] = PAYLOAD
        state.bundle_body = _bundle(base)
        # Uppercase digest must still match.
        state.bundle_body["artifacts"][0]["sha256"] = PAYLOAD_SHA.upper()
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        rc = main(
            ["--config", str(cfg), "install-local", "--dest", str(dest), "--engine", "corridor"]
        )
        captured = capsys.readouterr()
        assert rc == 0, captured.err
        payload = json.loads(captured.out)
        assert state.bundle_auth == [f"Bearer {TOKEN}"]
        assert "engine=corridor" in state.bundle_paths[0]
        installed = dest / "1.0.0" / "model.pt"
        assert installed.read_bytes() == PAYLOAD
        link = dest / "model.pt"
        assert link.is_symlink()
        assert os.readlink(link) == "1.0.0/model.pt"
        assert link.resolve() == installed.resolve()
        latest = json.loads((dest / "latest.json").read_text(encoding="utf-8"))
        assert latest["schema"] == "nilabs-local-weights/v1"
        assert latest["artifacts"][0]["sha256"] == PAYLOAD_SHA
        assert latest["artifacts"][0]["size_bytes"] == len(PAYLOAD)
        assert latest["local_expires_at"] == EXPIRES
        cmd = payload["launch_command"]
        assert cmd.startswith(("docker run ", "podman run "))
        assert f"-v {dest.resolve()}:/models:ro" in cmd
        assert payload["config_command"] == "nilabs config set-local http://127.0.0.1:8787/api/corridor"
        assert _leftover_temps(dest) == []


def test_install_local_sha256_mismatch_leaves_destination_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = _State()
    with _server(state) as base:
        state.files["/weights/model.pt"] = b"tampered-bytes-same-length!!"[: len(PAYLOAD)].ljust(len(PAYLOAD), b"!")
        assert len(state.files["/weights/model.pt"]) == len(PAYLOAD)
        assert hashlib.sha256(state.files["/weights/model.pt"]).hexdigest() != PAYLOAD_SHA
        state.bundle_body = _bundle(base)
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        target = dest / "1.0.0" / "model.pt"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"ORIGINAL")
        (dest / "latest.json").write_text("{}\n", encoding="utf-8")
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest)])
        err = capsys.readouterr().err
        assert rc != 0
        assert "sha256 mismatch" in err
        assert target.read_bytes() == b"ORIGINAL"
        assert (dest / "latest.json").read_text(encoding="utf-8") == "{}\n"
        assert _leftover_temps(dest) == []


def test_install_local_size_mismatch_leaves_destination_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = _State()
    with _server(state) as base:
        state.files["/weights/model.pt"] = PAYLOAD
        art = _artifact(base, size_bytes=len(PAYLOAD) + 5)
        state.bundle_body = _bundle(base, [art])
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        target = dest / "1.0.0" / "model.pt"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"ORIGINAL")
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest)])
        err = capsys.readouterr().err
        assert rc != 0
        assert "size mismatch" in err
        assert target.read_bytes() == b"ORIGINAL"
        assert not (dest / "latest.json").exists()
        assert _leftover_temps(dest) == []


def test_second_artifact_failure_does_not_publish_the_first(tmp_path: Path) -> None:
    state = _State()
    with _server(state) as base:
        state.files["/weights/model.pt"] = PAYLOAD
        state.files["/weights/aux.bin"] = b"nope"
        good = _artifact(base)
        bad = _artifact(
            base,
            filename="aux.bin",
            url=f"{base}/weights/aux.bin",
            sha256=hashlib.sha256(b"expected").hexdigest(),
            size_bytes=len(b"expected"),
        )
        state.bundle_body = _bundle(base, [good, bad])
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        target = dest / "1.0.0" / "model.pt"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"ORIGINAL")
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest)])
        assert rc != 0
        assert target.read_bytes() == b"ORIGINAL"
        assert not (dest / "1.0.0" / "aux.bin").exists()
        assert not (dest / "model.pt").exists()
        assert _leftover_temps(dest) == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("filename", "../evil"),
        ("filename", "/etc/passwd"),
        ("filename", "sub/dir"),
        ("filename", ".."),
        ("filename", "foo\\bar"),
        ("filename", "bad\x00name"),
        ("version", ".."),
        ("version", "../evil"),
        ("version", "/etc"),
        ("version", "sub/dir"),
        ("version", "v..1"),
    ],
)
def test_plan_rejects_path_traversal(tmp_path: Path, field: str, value: str) -> None:
    dest = tmp_path / "models"
    art = _artifact("https://weights.example", **{field: value})
    bundle = _bundle("https://weights.example", [art])
    with pytest.raises(NilabsError, match="invalid artifact|escapes destination"):
        plan_local_install(bundle, dest, engine="all")
    assert not dest.exists()


def test_plan_rejects_plaintext_offbox_url(tmp_path: Path) -> None:
    dest = tmp_path / "models"
    bundle = _bundle("http://weights.example")
    with pytest.raises(NilabsError, match="https"):
        plan_local_install(bundle, dest, engine="all")
    assert not dest.exists()


def test_install_local_refuses_unsafe_artifact_redirect(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = _State()
    redirect_hits = {"n": 0}

    class RedirectWeights(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/api/corridor/local-bundle":
                raw = json.dumps(state.bundle_body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path.startswith("/weights/"):
                redirect_hits["n"] += 1
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                self.end_headers()
                return
            self.send_error(404)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectWeights)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    _host, port = srv.server_address[:2]
    base = f"http://127.0.0.1:{port}"
    try:
        state.bundle_body = _bundle(base)
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        target = dest / "1.0.0" / "model.pt"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"ORIGINAL")
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest)])
        err = capsys.readouterr().err
        assert rc != 0
        assert "unsafe artifact redirect" in err
        assert "169.254.169.254" not in err
        assert target.read_bytes() == b"ORIGINAL"
        assert _leftover_temps(dest) == []
        assert redirect_hits["n"] == 1
    finally:
        _stop(srv, thread)


def test_install_local_path_traversal_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = _State()
    with _server(state) as base:
        state.files["/weights/model.pt"] = PAYLOAD
        state.bundle_body = _bundle(base, [_artifact(base, filename="../evil")])
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        sentinel = tmp_path / "sentinel.txt"
        sentinel.write_text("keep", encoding="utf-8")
        outside = tmp_path / "evil"
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest)])
        err = capsys.readouterr().err
        assert rc != 0
        assert "invalid artifact" in err
        assert not dest.exists()
        assert not outside.exists()
        assert sentinel.read_text(encoding="utf-8") == "keep"
        assert state.artifact_hits == 0


def test_install_local_rejects_symlink_version_directory(tmp_path: Path) -> None:
    state = _State()
    with _server(state) as base:
        state.files["/weights/model.pt"] = PAYLOAD
        state.bundle_body = _bundle(base)
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        outside = tmp_path / "outside"
        outside.mkdir()
        dest.mkdir()
        (dest / "1.0.0").symlink_to(outside, target_is_directory=True)
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest)])
        assert rc != 0
        assert list(outside.iterdir()) == []
        assert state.artifact_hits == 0


def test_install_local_dry_run_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = _State()
    with _server(state) as base:
        state.files["/weights/model.pt"] = PAYLOAD
        state.bundle_body = _bundle(base)
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        before = set(tmp_path.iterdir())
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest), "--dry-run"])
        captured = capsys.readouterr()
        assert rc == 0, captured.err
        payload = json.loads(captured.out)
        assert payload["dry_run"] is True
        art = payload["artifacts"][0]
        assert art["engine"] == "corridor"
        assert art["kind"] == "model"
        assert art["version"] == "1.0.0"
        assert art["filename"] == "model.pt"
        assert art["size_bytes"] == len(PAYLOAD)
        assert art["sha256"] == PAYLOAD_SHA
        assert art["target"] == str(dest.resolve() / "1.0.0" / "model.pt")
        assert not dest.exists()
        assert set(tmp_path.iterdir()) == before
        assert state.artifact_hits == 0


def test_install_local_unentitled_prints_payment_link(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = _State()
    state.bundle_status = 403
    state.bundle_body = {
        "error": "local_not_entitled",
        "message": "Local corridor entitlement expired.",
        "local_entitled": False,
        "local_expires_at": "2026-01-01T00:00:00Z",
        "payment_link": "https://northidaholabs.com/pay/local",
    }
    with _server(state) as base:
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest), "--dry-run"])
        err = capsys.readouterr().err
        assert rc != 0
        assert "Local corridor entitlement expired." in err
        assert "local_not_entitled" in err
        assert "https://northidaholabs.com/pay/local" in err
        assert "2026-01-01T00:00:00Z" in err
        assert not dest.exists()
        assert state.artifact_hits == 0


def test_install_local_requires_saved_token(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "config.json"
    save_config(NilabsConfig(), cfg)
    rc = main(["--config", str(cfg), "install-local", "--dest", str(tmp_path / "models")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "nilc_" in err
    assert not (tmp_path / "models").exists()


def test_cross_origin_weight_download_strips_bearer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    weights = _State()
    weights.files["/weights/model.pt"] = PAYLOAD
    api = _State()
    with _server(weights) as weights_base, _server(api) as api_base:
        api.bundle_body = _bundle(weights_base)
        cfg = _write_config(tmp_path, api_base)
        dest = tmp_path / "models"
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest), "--engine", "all"])
        assert rc == 0, capsys.readouterr().err
        assert api.bundle_auth == [f"Bearer {TOKEN}"]
        assert weights.artifact_auth == [None]
        assert (dest / "1.0.0" / "model.pt").read_bytes() == PAYLOAD


def test_model_pointer_copies_when_symlink_is_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nilabs.local_install as local_install

    def _no_symlink(src: str, dst: str) -> None:
        raise OSError("symlinks are not supported")

    monkeypatch.setattr(local_install.os, "symlink", _no_symlink)

    class _Client:
        def local_bundle(self, engine: str = "all") -> dict[str, Any]:
            return _bundle("https://weights.example")

        @contextmanager
        def open_download(self, url: str) -> Any:
            yield _Bytes(PAYLOAD)

    dest = tmp_path / "models"
    result = install_local_weights(_Client(), dest, engine="all")  # type: ignore[arg-type]
    link = dest / "model.pt"
    assert result["model_pointer"] == "copy"
    assert link.is_file()
    assert not link.is_symlink()
    assert link.read_bytes() == PAYLOAD
    assert (dest / "1.0.0" / "model.pt").read_bytes() == PAYLOAD


class _Bytes:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._off = 0

    def read(self, n: int) -> bytes:
        if self._off >= len(self._data):
            return b""
        chunk = self._data[self._off : self._off + min(n, 3)]
        self._off += len(chunk)
        return chunk


def test_doctor_and_status_report_entitlement_and_weight_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = _State()
    with _server(state) as base:
        state.files["/weights/model.pt"] = PAYLOAD
        state.bundle_body = _bundle(base)
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        rc = main(["--config", str(cfg), "install-local", "--dest", str(dest)])
        install_captured = capsys.readouterr()
        assert rc == 0, install_captured.err

        doc = run_doctor(cfg, home=tmp_path, check_local=False, check_cloud=True, models_dir=dest)
        assert doc["local_entitled"] is True
        assert doc["local_expires_at"] == EXPIRES
        assert doc["cloud"]["local_entitled"] is True
        assert doc["cloud"]["local_expires_at"] == EXPIRES
        assert doc["local_weights"]["verified"] is True
        assert doc["local_weights"]["status"] == "verified"

        weight = dest / "1.0.0" / "model.pt"
        tampered = bytearray(weight.read_bytes())
        tampered[0] ^= 0xFF
        weight.write_bytes(bytes(tampered))
        corrupt = run_doctor(cfg, home=tmp_path, check_local=False, check_cloud=False, models_dir=dest)
        assert corrupt["local_entitled"] is None
        assert corrupt["local_weights"]["verified"] is False
        assert corrupt["local_weights"]["status"] == "corrupt"

        weight.unlink()
        missing = run_doctor(cfg, home=tmp_path, check_local=False, check_cloud=False, models_dir=dest)
        assert missing["local_weights"]["verified"] is False
        assert missing["local_weights"]["status"] == "missing"

        empty = tmp_path / "empty-models"
        absent = run_doctor(cfg, home=tmp_path, check_local=False, check_cloud=False, models_dir=empty)
        assert absent["local_weights"]["status"] == "missing"
        assert absent["local_weights"]["verified"] is False

        status_rc = main(["--config", str(cfg), "status", "--cloud"])
        status_out = json.loads(capsys.readouterr().out)
        assert status_rc == 0
        assert status_out["local_entitled"] is True
        assert status_out["local_expires_at"] == EXPIRES
        assert status_out["cloud"]["local_entitled"] is True
        assert status_out["cloud"]["account"]["local_entitled"] is True
        assert "verified" in status_out["local_weights"]


def _make_nilm_zip(entries: dict[str, bytes]) -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_install_local_nilm_unpacks_encrypted_weights_and_license(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zip_bytes = _make_nilm_zip(
        {
            "corridor-ground.nilm": b"NILM1-ground-ciphertext",
            "corridor-vert.nilm": b"NILM1-vert-ciphertext",
            "model-manifest.json": json.dumps({"format": "nilm-v1", "version": "v6.3"}).encode("utf-8"),
            "nilabs.lic": json.dumps({"payload": {"license_id": "NIL-2026-AABBCCDD"}}).encode("utf-8"),
        }
    )
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    state = _State()
    with _server(state) as base:
        state.files["/weights/buyer.zip"] = zip_bytes
        nilm_art = {
            "engine": "corridor_nilm",
            "kind": "nilm_bundle",
            "version": "v6.3",
            "license_id": "NIL-2026-AABBCCDD",
            "updates_until": "2027-12-26",
            "filename": "nilabs-corridor-v6.3-NIL-2026-AABBCCDD.zip",
            "url": f"{base}/weights/buyer.zip",
            "sha256": zip_sha,
            "size_bytes": len(zip_bytes),
        }
        state.bundle_body = {
            "local_entitled": True,
            "local_expires_at": EXPIRES,
            "expires_in_seconds": 3600,
            "nilm_fulfillment_status": "ready",
            "nilm_bundle": nilm_art,
            "artifacts": [nilm_art],
        }
        cfg = _write_config(tmp_path, base)
        dest = tmp_path / "models"
        pcc_models = tmp_path / "pcc_models"
        lic_dest = tmp_path / "cfg" / "nilabs.lic"

        rc = main(
            [
                "--config",
                str(cfg),
                "install-local",
                "--dest",
                str(dest),
                "--engine",
                "nilm",
                "--pcc-models-dir",
                str(pcc_models),
                "--license-dest",
                str(lic_dest),
            ]
        )
        captured = capsys.readouterr()
        assert rc == 0, captured.err
        report = json.loads(captured.out)
        assert report["ok"] is True
        assert report["nilm_installed"] is True
        assert report["license_id"] == "NIL-2026-AABBCCDD"
        assert (pcc_models / "corridor-v6.3" / "corridor-ground.nilm").read_bytes() == b"NILM1-ground-ciphertext"
        assert (pcc_models / "corridor-v6.3" / "corridor-vert.nilm").read_bytes() == b"NILM1-vert-ciphertext"
        assert (pcc_models / "corridor-v6.3" / "nilabs.lic").is_file()
        assert lic_dest.is_file()
        assert (lic_dest.stat().st_mode & 0o777) == 0o600
        assert state.bundle_paths == ["/api/corridor/local-bundle?engine=nilm"]


def test_install_local_nilm_rejects_plaintext_onnx_in_zip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_zip = _make_nilm_zip(
        {
            "corridor-ground.onnx": b"plaintext-leak",
            "model-manifest.json": b"{}",
            "nilabs.lic": b"{}",
        }
    )
    state = _State()
    with _server(state) as base:
        state.files["/weights/bad.zip"] = bad_zip
        art = {
            "engine": "corridor_nilm",
            "kind": "nilm_bundle",
            "version": "v6.3",
            "filename": "bad.zip",
            "url": f"{base}/weights/bad.zip",
            "sha256": hashlib.sha256(bad_zip).hexdigest(),
            "size_bytes": len(bad_zip),
        }
        state.bundle_body = {
            "local_entitled": True,
            "local_expires_at": EXPIRES,
            "nilm_fulfillment_status": "ready",
            "artifacts": [art],
        }
        cfg = _write_config(tmp_path, base)
        pcc_models = tmp_path / "pcc_models"
        lic_dest = tmp_path / "cfg" / "nilabs.lic"
        rc = main(
            [
                "--config",
                str(cfg),
                "install-local",
                "--dest",
                str(tmp_path / "models"),
                "--engine",
                "nilm",
                "--pcc-models-dir",
                str(pcc_models),
                "--license-dest",
                str(lic_dest),
            ]
        )
        captured = capsys.readouterr()
        assert rc != 0
        assert "plaintext weight" in captured.err.lower()
        assert not pcc_models.exists()
        assert not lic_dest.exists()


def test_install_local_nilm_handles_202_pending_gracefully(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = _State()
    with _server(state) as base:
        state.bundle_status = 202
        state.bundle_body = {
            "error": "nilm_bundle_pending",
            "local_entitled": True,
            "local_expires_at": EXPIRES,
            "nilm_fulfillment_status": "pending",
        }
        cfg = _write_config(tmp_path, base)
        rc = main(["--config", str(cfg), "install-local", "--dest", str(tmp_path / "models"), "--engine", "nilm"])
        captured = capsys.readouterr()
        assert rc == 2
        out = json.loads(captured.out)
        assert out["pending"] is True
        assert out["nilm_fulfillment_status"] == "pending"
