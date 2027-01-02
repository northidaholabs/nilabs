"""Checks for the local-first CI gate in northidaholabs/nilabs."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_local_ci_check_script_exists_and_is_executable() -> None:
    script = REPO_ROOT / "ci" / "check.sh"
    assert script.is_file(), "ci/check.sh must exist"
    assert os.access(script, os.X_OK), "ci/check.sh must be executable"


def test_ci_workflow_is_manual_dispatch_only() -> None:
    wf = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in wf
    assert "pull_request:" not in wf
