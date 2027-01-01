"""Update checks request read-only metadata and never retry a pending bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from test_install_local import EXPIRES, _make_nilm_zip, _server, _State, _write_config

from nilabs import update as upd
from nilabs.cli import main


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("NILABS_CONFIG", raising=False)
    monkeypatch.setattr(upd, "find_container_runtime", lambda: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)


def serve(state: _State, base: str, version: str) -> None:
    z = _make_nilm_zip(
        {
            "corridor-ground.nilm": version.encode(),
            "model-manifest.json": json.dumps({"version": version}).encode(),
            "nilabs.lic": b"{}",
        }
    )
    state.files["/weights/buyer.zip"] = z
    state.bundle_status = 200
    state.bundle_body = {
        "local_entitled": True,
        "local_expires_at": EXPIRES,
        "nilm_fulfillment_status": "ready",
        "artifacts": [
            {
                "engine": "corridor_nilm",
                "kind": "nilm_bundle",
                "version": version,
                "filename": f"bundle-{version}.zip",
                "url": f"{base}/weights/buyer.zip",
                "sha256": hashlib.sha256(z).hexdigest(),
                "size_bytes": len(z),
            }
        ],
    }


def active(dest: Path) -> str:
    return json.loads((dest / "latest.json").read_text())["artifacts"][0]["version"]


def test_nilm_check_sends_check_flag_and_install_does_not(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    state = _State()
    dest = Path.home() / ".nilabs" / "models"
    with _server(state) as base:
        cfg = _write_config(tmp_path, base)
        serve(state, base, "v6.2")
        assert main(["--config", str(cfg), "install-local", "--engine", "nilm"]) == 0
        serve(state, base, "v6.3")
        hits = state.artifact_hits
        state.bundle_paths.clear()
        capsys.readouterr()
        assert main(["--config", str(cfg), "update", "--check", "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["available_version"] == "v6.3"
        assert state.bundle_paths == ["/api/corridor/local-bundle?engine=nilm&check=1"]
        assert state.artifact_hits == hits

        state.bundle_paths.clear()
        assert main(["--config", str(cfg), "update", "--json"]) == 0
        assert state.bundle_paths == [
            "/api/corridor/local-bundle?engine=nilm&check=1",
            "/api/corridor/local-bundle?engine=nilm",
        ]
        assert active(dest) == "v6.3"
        pcc = Path.home() / ".local" / "share" / "pointcloudcraft" / "models"
        assert (pcc / "corridor-v6.3" / "corridor-ground.nilm").read_bytes() == b"v6.3"

        assert main(["--config", str(cfg), "update", "--rollback"]) == 0
        assert active(dest) == "v6.2"
        assert (pcc / "corridor-v6.2" / "corridor-ground.nilm").read_bytes() == b"v6.2"


@pytest.mark.parametrize(
    "body",
    [
        {
            "error": "nilm_bundle_pending",
            "local_entitled": True,
            "local_expires_at": EXPIRES,
            "nilm_fulfillment_status": "pending",
        },
        {},
    ],
)
def test_202_on_check_reports_update_pending_without_retry(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str], body: dict
) -> None:
    state = _State()
    dest = Path.home() / ".nilabs" / "models"
    with _server(state) as base:
        cfg = _write_config(tmp_path, base)
        serve(state, base, "v6.2")
        assert main(["--config", str(cfg), "install-local", "--engine", "nilm"]) == 0
        before = (dest / "latest.json").read_bytes()
        hits = state.artifact_hits
        state.bundle_status = 202
        state.bundle_body = body
        state.bundle_paths.clear()
        capsys.readouterr()
        assert main(["--config", str(cfg), "update", "--check"]) == 0
        captured = capsys.readouterr()
        assert "Update pending. The watermarked model bundle is still being prepared." in captured.out
        assert state.bundle_paths == ["/api/corridor/local-bundle?engine=nilm&check=1"]
        saved = json.loads((cfg.parent / "update-status.json").read_text())
        assert saved["pending"] is True
        assert saved["update_available"] is False
        assert saved["current_version"] == "v6.2"
        assert (dest / "latest.json").read_bytes() == before
        assert state.artifact_hits == hits


def test_entitled_payment_link_is_saved_when_server_sends_it(tmp_path: Path, isolated: None) -> None:
    state = _State()
    with _server(state) as base:
        cfg = _write_config(tmp_path, base)
        serve(state, base, "v6.3")
        state.bundle_body["payment_link"] = "https://northidaholabs.com/pay/local"
        assert main(["--config", str(cfg), "update", "--check", "--engine", "nilm", "--json"]) == 0
        saved = json.loads((cfg.parent / "update-status.json").read_text())
        assert saved["payment_link"] == "https://northidaholabs.com/pay/local"
