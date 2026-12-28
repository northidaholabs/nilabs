"""Regression tests for Official MCP Registry server.json consistency."""

from __future__ import annotations

import json
from pathlib import Path

import tomllib

from nilabs import __version__

ROOT = Path(__file__).resolve().parent.parent


def test_server_json_matches_package_and_schema() -> None:
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_version = pyproject["project"]["version"]

    assert server["$schema"] == "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
    assert server["name"] == "io.github.northidaholabs/nilabs"
    assert len(server["description"]) <= 100
    assert server["version"] == pkg_version
    assert server["version"] == __version__

    packages = server["packages"]
    assert len(packages) >= 1
    pypi_pkg = packages[0]
    assert pypi_pkg["registryType"] == "pypi"
    assert pypi_pkg["identifier"] == "nilabs"
    assert pypi_pkg["version"] == pkg_version


def test_readme_contains_mcp_name_tag() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "<!-- mcp-name: io.github.northidaholabs/nilabs -->" in readme
