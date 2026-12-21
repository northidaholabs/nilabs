"""Tests for zero-friction adoption commands: doctor, watch, and install-agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nilabs.agent_install import install_agent
from nilabs.cli import main
from nilabs.client import NilabsError, RunResult
from nilabs.doctor import run_doctor
from nilabs.watch import watch_folder


class _StubClient:
    def __init__(self, *, fail_stem: str | None = None) -> None:
        self.fail_stem = fail_stem
        self.calls: list[tuple[str, Path, Path]] = []

    def run(
        self,
        engine: str,
        input_path: Path,
        out_dir: Path,
        *,
        options: dict[str, Any] | None = None,
        poll_s: float = 2.0,
        timeout_s: float = 3600.0,
    ) -> RunResult:
        self.calls.append((engine, input_path, out_dir))
        if self.fail_stem and input_path.stem == self.fail_stem:
            raise NilabsError("simulated engine failure")
        out_dir.mkdir(parents=True, exist_ok=True)
        dxf = out_dir / f"{input_path.stem}.dxf"
        dxf.write_text("0\nEOF\n", encoding="utf-8")
        return RunResult(
            job_id=f"job-{input_path.stem}",
            engine=engine,
            execution="local",
            zip_path=out_dir / f"{input_path.stem}.zip",
            extract_dir=out_dir,
            artifacts={"dxf": str(dxf)},
            receipt={"schema": "nilabs-receipt/v1"},
            remaining_runs=None,
            caveat="Drafting aid for licensed review.",
        )


def test_doctor_offline_reports_structured_diagnostics(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    doc = run_doctor(cfg, home=tmp_path, check_local=False, check_cloud=False)
    assert doc["ok"] is True
    assert doc["ready"] is False
    assert doc["allow_cloud_mcp"] is False
    assert doc["agent_skills_installed"]["claude"] is False
    assert any("install-agent" in s for s in doc["next_steps"])


def test_doctor_cli_no_network_outputs_json(tmp_path: Path, capsys: Any) -> None:
    rc = main(["--config", str(tmp_path / "config.json"), "doctor", "--no-network"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert "python_version" in payload


def test_install_agent_dry_run_and_apply(tmp_path: Path) -> None:
    dry = install_agent("all", home=tmp_path, apply=False)
    assert dry["applied"] is False
    assert len(dry["actions"]) == 4
    assert all(not Path(a["skill_path"]).exists() for a in dry["actions"])

    applied = install_agent("all", home=tmp_path, apply=True)
    assert applied["applied"] is True
    for action in applied["actions"]:
        p = Path(action["skill_path"])
        assert p.is_file()
        assert "name: nilabs" in p.read_text(encoding="utf-8")
    assert "claude mcp add nilabs" in applied["mcp_registration"]["claude_code"]

    doc = run_doctor(tmp_path / "config.json", home=tmp_path, check_local=False, check_cloud=False)
    assert all(doc["agent_skills_installed"].values())


def test_watch_folder_processes_and_routes_success_and_failure(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    outbox = tmp_path / "outbox"
    inbox.mkdir()
    (inbox / "good.laz").write_bytes(b"laz")
    (inbox / "bad.laz").write_bytes(b"laz")
    (inbox / "downloading.laz.part").write_bytes(b"partial")
    (inbox / "notes.txt").write_text("ignore", encoding="utf-8")

    stub = _StubClient(fail_stem="bad")
    events = watch_folder("corridor", inbox, outbox, stub, once=True)  # type: ignore[arg-type]

    assert len(events) == 2
    by_in = {e["input"]: e for e in events}
    assert by_in["good.laz"]["ok"] is True
    assert by_in["bad.laz"]["ok"] is False

    assert (inbox / "processed" / "good.laz").is_file()
    assert (outbox / "good" / "good.dxf").is_file()
    assert (inbox / "failed" / "bad.laz").is_file()
    assert (inbox / "failed" / "bad.laz.error.txt").is_file()
    assert (inbox / "downloading.laz.part").is_file()
    assert (inbox / "notes.txt").is_file()
