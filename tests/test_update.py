
"""Tests for opt-in update checks, updates, rollback, schedules, and reminders."""

from __future__ import annotations

import io
import json
import socket
import subprocess
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from test_install_local import (
    EXPIRES,
    PAYLOAD,
    _artifact,
    _bundle,
    _server,
    _State,
    _write_config,
)

from nilabs import update as upd
from nilabs.cli import main
from nilabs.mcp_server import dispatch_tool

PAYLOAD2 = b"nilabs-corridor-weights-v2\n"


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("NILABS_CONFIG", raising=False)
    monkeypatch.setattr(upd, "find_container_runtime", lambda: None)
    monkeypatch.setattr(upd, "remote_container_digest", lambda timeout=15.0: None)
    return home


def _install(tmp_path: Path, base: str, state: _State, version: str = "1.0.0", payload: bytes = PAYLOAD) -> Path:
    import hashlib

    state.files["/weights/model.pt"] = payload
    state.bundle_body = _bundle(
        base,
        [_artifact(base, version=version, sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload))],
    )
    cfg = _write_config(tmp_path, base)
    dest = tmp_path / "models"
    rc = main(["--config", str(cfg), "install-local", "--dest", str(dest)])
    assert rc == 0
    return dest


def _serve_version(base: str, state: _State, version: str, payload: bytes) -> None:
    import hashlib

    state.files["/weights/model.pt"] = payload
    state.bundle_body = _bundle(
        base,
        [_artifact(base, version=version, sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload))],
    )


def _status(cfg: Path) -> dict[str, Any]:
    return json.loads((cfg.parent / "update-status.json").read_text())


def test_check_reports_newer_and_writes_status_without_downloading(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = _State()
    with _server(state) as base:
        dest = _install(tmp_path, base, state)
        cfg = tmp_path / "config.json"
        _serve_version(base, state, "1.1.0", PAYLOAD2)
        hits = state.artifact_hits
        capsys.readouterr()
        rc = main(["--config", str(cfg), "update", "--check", "--dest", str(dest), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert out["current_version"] == "1.0.0"
        assert out["available_version"] == "1.1.0"
        assert out["update_available"] is True
        assert out["local_expires_at"] == EXPIRES
        assert state.artifact_hits == hits
        saved = _status(cfg)
        for key in ("current_version", "available_version", "local_expires_at", "checked_at"):
            assert key in saved
        assert not list(cfg.parent.glob(".update-status.json.*"))
        assert json.loads((dest / "latest.json").read_text())["artifacts"][0]["version"] == "1.0.0"


def test_check_up_to_date(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = _State()
    with _server(state) as base:
        dest = _install(tmp_path, base, state)
        capsys.readouterr()
        rc = main(["--config", str(tmp_path / "config.json"), "update", "--check", "--dest", str(dest)])
        assert rc == 0
        assert "up to date" in capsys.readouterr().out


def test_check_not_entitled_records_expiry_and_payment_link(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = _State()
    with _server(state) as base:
        dest = _install(tmp_path, base, state)
        cfg = tmp_path / "config.json"
        state.bundle_status = 403
        state.bundle_body = {
            "error": "local_not_entitled",
            "local_entitled": False,
            "local_expires_at": "2026-12-01T00:00:00Z",
            "payment_link": "https://northidaholabs.com/pay/local",
        }
        rc = main(["--config", str(cfg), "update", "--check", "--dest", str(dest), "--json"])
        assert rc == 0
        saved = _status(cfg)
        assert saved["local_entitled"] is False
        assert saved["payment_link"] == "https://northidaholabs.com/pay/local"
        assert saved["current_version"] == "1.0.0"
        assert (dest / "1.0.0" / "model.pt").read_bytes() == PAYLOAD
        capsys.readouterr()
        main(["--config", str(cfg), "update", "--check", "--dest", str(dest)])
        assert "This license doesn't include model updates." in capsys.readouterr().out
        main(["--config", str(cfg), "update", "--dest", str(dest)])
        assert "This license doesn't include model updates." in capsys.readouterr().out


def test_update_installs_new_weights_and_keeps_previous(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = _State()
    with _server(state) as base:
        dest = _install(tmp_path, base, state)
        cfg = tmp_path / "config.json"
        _serve_version(base, state, "1.1.0", PAYLOAD2)
        capsys.readouterr()
        rc = main(["--config", str(cfg), "update", "--dest", str(dest), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0, out
        assert out["weights_updated"] is True
        assert (dest / "1.1.0" / "model.pt").read_bytes() == PAYLOAD2
        assert (dest / "1.0.0" / "model.pt").read_bytes() == PAYLOAD
        assert (dest / "previous.json").is_file()
        assert _status(cfg)["current_version"] == "1.1.0"
        assert _status(cfg)["update_available"] is False


@pytest.mark.parametrize("tamper", ["sha", "size"])
def test_tampered_or_short_download_keeps_working_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tamper: str
) -> None:
    import hashlib

    state = _State()
    with _server(state) as base:
        dest = _install(tmp_path, base, state)
        cfg = tmp_path / "config.json"
        before_latest = (dest / "latest.json").read_bytes()
        before_link = (dest / "model.pt").resolve()
        if tamper == "sha":
            state.files["/weights/model.pt"] = PAYLOAD2
            art = _artifact(base, version="1.1.0", sha256=hashlib.sha256(b"other").hexdigest(), size_bytes=len(PAYLOAD2))
        else:
            state.files["/weights/model.pt"] = PAYLOAD2
            art = _artifact(base, version="1.1.0", sha256=hashlib.sha256(PAYLOAD2).hexdigest(), size_bytes=len(PAYLOAD2) + 5)
        state.bundle_body = _bundle(base, [art])
        rc = main(["--config", str(cfg), "update", "--dest", str(dest)])
        assert rc != 0
        assert (dest / "latest.json").read_bytes() == before_latest
        assert (dest / "model.pt").resolve() == before_link
        assert (dest / "1.0.0" / "model.pt").read_bytes() == PAYLOAD
        leftovers = [p for p in dest.rglob("*") if p.name.endswith(".partial")]
        assert leftovers == []


def test_rollback_flips_pointer_back_and_forward(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = _State()
    with _server(state) as base:
        dest = _install(tmp_path, base, state)
        cfg = tmp_path / "config.json"
        _serve_version(base, state, "1.1.0", PAYLOAD2)
        assert main(["--config", str(cfg), "update", "--dest", str(dest)]) == 0
        assert (dest / "model.pt").resolve() == (dest / "1.1.0" / "model.pt").resolve()
        capsys.readouterr()
        rc = main(["--config", str(cfg), "update", "--rollback", "--dest", str(dest)])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert out["rolled_back_to"] == "1.0.0"
        assert (dest / "model.pt").resolve() == (dest / "1.0.0" / "model.pt").resolve()
        assert json.loads((dest / "latest.json").read_text())["artifacts"][0]["version"] == "1.0.0"
        assert _status(cfg)["current_version"] == "1.0.0"
        # Roll forward again.
        assert main(["--config", str(cfg), "update", "--rollback", "--dest", str(dest)]) == 0
        assert (dest / "model.pt").resolve() == (dest / "1.1.0" / "model.pt").resolve()


def test_rollback_without_previous_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--config", str(tmp_path / "config.json"), "update", "--rollback", "--dest", str(tmp_path / "models")])
    assert rc != 0
    assert "no previous version" in capsys.readouterr().err


def test_update_requires_token(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--config", str(tmp_path / "config.json"), "update", "--check"])
    assert rc == 2


# ------------------------------------------------------------------ container


class _Runtime:
    def __init__(self, local: str, after: str | None = None, pull_rc: int = 0) -> None:
        self.local = local
        self.after = after
        self.pull_rc = pull_rc
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        if argv[1:3] == ["image", "inspect"]:
            if "RepoDigests" in argv[4]:
                return subprocess.CompletedProcess(argv, 0, json.dumps([f"northidaholabs/nil-corridor@{self.local}"]), "")
            return subprocess.CompletedProcess(argv, 0, "sha256:oldid\n", "")
        if argv[1] == "pull":
            if self.pull_rc == 0 and self.after:
                self.local = self.after
            return subprocess.CompletedProcess(argv, self.pull_rc, "", "pull failed" if self.pull_rc else "")
        return subprocess.CompletedProcess(argv, 0, "", "")


D1 = "sha256:" + "1" * 64
D2 = "sha256:" + "2" * 64


def test_container_check_detects_newer_digest() -> None:
    rt = _Runtime(D1)
    info = upd.container_status(runner=rt, remote_digest=lambda: D2, runtime="/usr/bin/podman")
    assert info["in_use"] is True
    assert info["update_available"] is True
    assert not any(c[1] == "pull" for c in rt.calls)


def test_container_not_in_use_when_image_missing() -> None:
    def missing(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "no such image")

    info = upd.container_status(runner=missing, remote_digest=lambda: D2, runtime="podman")
    assert info["in_use"] is False
    assert info["update_available"] is False


def test_container_pull_digest_mismatch_retags_old_image() -> None:
    rt = _Runtime(D1, after=D2)
    with pytest.raises(Exception, match="digest mismatch"):
        upd.pull_container("podman", rt, remote_digest=lambda: "sha256:" + "3" * 64)
    assert ["podman", "tag", "sha256:oldid", upd.CONTAINER_IMAGE] in rt.calls


def test_container_pull_success() -> None:
    rt = _Runtime(D1, after=D2)
    res = upd.pull_container("podman", rt, remote_digest=lambda: D2)
    assert res["pulled"] is True and res["changed"] is True


def test_update_pulls_container_when_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    state = _State()
    rt = _Runtime(D1, after=D2)
    monkeypatch.setattr(upd, "find_container_runtime", lambda: "podman")
    monkeypatch.setattr(upd, "remote_container_digest", lambda timeout=15.0: D2)
    monkeypatch.setattr(upd.subprocess, "run", rt)
    with _server(state) as base:
        dest = _install(tmp_path, base, state)
        cfg = tmp_path / "config.json"
        capsys.readouterr()
        rc = main(["--config", str(cfg), "update", "--check", "--dest", str(dest), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert out["container"]["update_available"] is True
        rc = main(["--config", str(cfg), "update", "--dest", str(dest), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert out["container"]["pulled"] is True
        assert ["podman", "pull", upd.CONTAINER_IMAGE] in rt.calls


def test_failed_container_pull_leaves_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _State()
    rt = _Runtime(D1, pull_rc=1)
    monkeypatch.setattr(upd, "find_container_runtime", lambda: "podman")
    monkeypatch.setattr(upd, "remote_container_digest", lambda timeout=15.0: D2)
    monkeypatch.setattr(upd.subprocess, "run", rt)
    with _server(state) as base:
        dest = _install(tmp_path, base, state)
        before = (dest / "latest.json").read_bytes()
        _serve_version(base, state, "1.1.0", PAYLOAD2)
        rc = main(["--config", str(tmp_path / "config.json"), "update", "--dest", str(dest)])
        assert rc != 0
        assert (dest / "latest.json").read_bytes() == before


# ------------------------------------------------------------------ schedule


def test_schedule_files_linux() -> None:
    files = upd.render_schedule_files("linux", ["nilabs"])
    assert set(files) == {"nilabs-update-check.service", "nilabs-update-check.timer"}
    assert "ExecStart=nilabs update --check" in files["nilabs-update-check.service"]
    assert "RandomizedDelaySec=" in files["nilabs-update-check.timer"]
    assert "OnCalendar=daily" in files["nilabs-update-check.timer"]


def test_schedule_files_macos() -> None:
    import plistlib

    files = upd.render_schedule_files("darwin", ["nilabs"])
    doc = plistlib.loads(next(iter(files.values())).encode())
    assert doc["Label"] == upd.LAUNCHD_LABEL
    assert "update --check" in " ".join(doc["ProgramArguments"])
    assert "RANDOM" in " ".join(doc["ProgramArguments"])
    assert doc["RunAtLoad"] is False


def test_schedule_files_windows() -> None:
    import xml.etree.ElementTree as ET

    files = upd.render_schedule_files("win32", ["nilabs"])
    root = ET.fromstring(next(iter(files.values())))
    text = ET.tostring(root, encoding="unicode")
    assert "RandomDelay" in text
    assert "update --check" in text


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_install_and_remove_schedule_per_os(tmp_path: Path, isolated_home: Path, platform: str) -> None:
    calls: list[list[str]] = []

    def runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    res = upd.install_schedule(platform=platform, runner=runner, home=isolated_home)
    assert res["created"]
    for path in res["created"]:
        assert Path(path).is_file()
    assert all(str(isolated_home) in p for p in res["created"])
    if platform == "linux":
        assert (isolated_home / ".config/systemd/user/nilabs-update-check.timer").is_file()
    if platform == "darwin":
        assert (isolated_home / "Library/LaunchAgents" / f"{upd.LAUNCHD_LABEL}.plist").is_file()
    if platform == "win32":
        assert any(c[0] == "schtasks" for c in calls)
    removed = upd.remove_schedule(platform=platform, runner=runner, home=isolated_home)
    assert removed["removed"]
    for path in res["created"]:
        assert not Path(path).exists()


def test_cli_install_schedule_prints_created(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(upd.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))
    rc = main(["--config", str(tmp_path / "config.json"), "update", "--install-schedule"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["created"]


# ------------------------------------------------------------------ install prompt


def _schedule_marker(home: Path) -> bool:
    d = home / ".config" / "nilabs" / "schedule"
    return d.exists() and any(d.iterdir())


def test_prompt_default_no(tmp_path: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _State()
    asked: list[str] = []
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    real_offer = upd.offer_schedule_at_install

    def offer(**kw: Any) -> dict[str, Any]:
        def prompt(text: str) -> str:
            asked.append(text)
            return ""

        kw["prompt"] = prompt
        return real_offer(**kw)

    monkeypatch.setattr("nilabs.cli.offer_schedule_at_install", offer)
    with _server(state) as base:
        _install(tmp_path, base, state)
    assert asked and "[y/N]" in asked[0]
    assert not _schedule_marker(isolated_home)


def test_prompt_yes_enables(tmp_path: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _State()
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr(upd.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))
    real_offer = upd.offer_schedule_at_install

    def offer(**kw: Any) -> dict[str, Any]:
        kw["prompt"] = lambda text: "y"
        return real_offer(**kw)

    monkeypatch.setattr("nilabs.cli.offer_schedule_at_install", offer)
    with _server(state) as base:
        _install(tmp_path, base, state)
    assert _schedule_marker(isolated_home)


def test_non_interactive_never_enables(tmp_path: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _State()
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)

    def boom(text: str) -> str:
        raise AssertionError("prompted in non-interactive run")

    monkeypatch.setattr("builtins.input", boom)
    with _server(state) as base:
        _install(tmp_path, base, state)
    assert not _schedule_marker(isolated_home)


def test_yes_flag_never_enables_even_on_tty(tmp_path: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _State()
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)

    def boom(text: str) -> str:
        raise AssertionError("prompted with --yes")

    monkeypatch.setattr("builtins.input", boom)
    with _server(state) as base:
        state.files["/weights/model.pt"] = PAYLOAD
        state.bundle_body = _bundle(base)
        cfg = _write_config(tmp_path, base)
        rc = main(["--config", str(cfg), "install-local", "--dest", str(tmp_path / "models"), "--yes"])
    assert rc == 0
    assert not _schedule_marker(isolated_home)


def test_schedule_updates_flag_opts_in(tmp_path: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _State()
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    monkeypatch.setattr(upd.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))
    with _server(state) as base:
        state.files["/weights/model.pt"] = PAYLOAD
        state.bundle_body = _bundle(base)
        cfg = _write_config(tmp_path, base)
        rc = main(["--config", str(cfg), "install-local", "--dest", str(tmp_path / "models"), "--schedule-updates"])
    assert rc == 0
    assert _schedule_marker(isolated_home)


def test_dry_run_does_not_offer(tmp_path: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _State()
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda text: (_ for _ in ()).throw(AssertionError("prompted")))
    with _server(state) as base:
        state.bundle_body = _bundle(base)
        cfg = _write_config(tmp_path, base)
        assert main(["--config", str(cfg), "install-local", "--dest", str(tmp_path / "models"), "--dry-run"]) == 0
    assert not _schedule_marker(isolated_home)


# ------------------------------------------------------------------ reminders and MCP


def _iso_in(days: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.mark.parametrize(
    ("days", "needle"),
    [(60, None), (20, "within 30 days"), (3, "within 7 days"), (-1, "ended on")],
)
def test_renewal_reminder_windows(days: float, needle: str | None) -> None:
    status = {"local_expires_at": _iso_in(days), "payment_link": "https://northidaholabs.com/pay/local"}
    line = upd.renewal_reminder(status)
    if needle is None:
        assert line is None
    else:
        assert line is not None and needle in line
        assert "https://northidaholabs.com/pay/local" in line


def test_cli_prints_reminder_from_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "config.json"
    (tmp_path / "update-status.json").write_text(json.dumps({"local_expires_at": _iso_in(5)}))
    main(["--config", str(cfg), "config", "show"])
    assert "within 7 days" in capsys.readouterr().err


def test_mcp_update_status_reads_file_only(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    is_error, payload = dispatch_tool("nilabs_update_status", {}, config_path=cfg)
    assert is_error is False
    assert payload["available"] is False
    (tmp_path / "update-status.json").write_text(
        json.dumps({"current_version": "1.0.0", "available_version": "1.1.0", "local_expires_at": _iso_in(10)})
    )
    is_error, payload = dispatch_tool("nilabs_update_status", {}, config_path=cfg)
    assert payload["available"] is True
    assert payload["status"]["available_version"] == "1.1.0"
    assert "within 30 days" in payload["renewal_reminder"]


# ------------------------------------------------------------------ no network


def test_no_network_from_local_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network call attempted")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    cfg = str(tmp_path / "config.json")
    dest = str(tmp_path / "models")
    monkeypatch.setattr(upd.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))
    for argv in (
        ["--config", cfg, "config", "show"],
        ["--config", cfg, "onnx", "inspect"],
        ["--config", cfg, "update", "--rollback", "--dest", dest],
        ["--config", cfg, "update", "--install-schedule"],
        ["--config", cfg, "update", "--remove-schedule"],
        ["--config", cfg, "install-agent"],
    ):
        try:
            main(argv)
        except SystemExit:
            pass
    dispatch_tool("nilabs_update_status", {}, config_path=Path(cfg))
    dispatch_tool("nilabs_onnx_status", {}, config_path=Path(cfg))


def test_version_compare() -> None:
    assert upd.is_newer("1.1.0", "1.0.0")
    assert not upd.is_newer("1.0.0", "1.1.0")
    assert upd.is_newer("v6.3", "v6.2")
    assert not upd.is_newer("v6.2", "v6.3")
    assert not upd.is_newer("1.0.0", "1.0.0")
    assert upd.is_newer("1.0.0", None)
