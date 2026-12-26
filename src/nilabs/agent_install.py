"""One-command agentic skill + MCP registration helper (`nilabs install-agent`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nilabs.doctor import AGENT_SKILL_TARGETS

DEFAULT_SKILL_MD = """---
name: nilabs
description: >-
  Run North Idaho Labs (NILabs) deterministic spatial engines (corridor
  LiDAR, forestry canopy / CanopyLift-3D, thermal PV solar, GPR subsurface
  utilities, sonar/bathymetry) via the local air-gapped engine or
  human-approved cloud GPU worker. Use whenever a user asks to convert
  .las/.laz, forestry stands, thermal PV FLIR/GeoTIFF, GPR .dzt/.dt1/.rd3,
  or bathymetry CSV/XYZ/GeoTIFF files into layered 3D DXF/GeoJSON/GIS
  inventories and QA reports.
---

# NILabs Spatial-to-CAD Skill

## Hard Rules (Never Violate)

1. **Deterministic metrology boundary:** Never invent coordinates, depths, temperatures, volumes, tree counts, or feature counts. Report only numbers returned by `nilabs` tools or `receipt.json`.
2. **Air-gap and cloud safety:** Default to `nilabs_run_local`. Never attempt to upload sensitive/NDA files to the cloud unless the human explicitly asked for cloud execution and enabled `allow_cloud_mcp` via `nilabs config set-cloud-mcp true`.
3. **Claim honesty:** Preserve the `caveat` returned in every tool response. All NILabs outputs are **CAD drafting / forestry inventory / triage aids** for review by a licensed surveyor, forester, hydrographer, thermographer, or SUE engineer. They are never a sealed survey, timber cruise, or certified audit.
4. **Surface uncertainty layers explicitly:** Always highlight low-confidence layers (`SUGGEST_*`, `BATHY_CONFIDENCE_LOW`, `GPR_CONFIDENCE_LOW`, `PV_HOTSPOT_HIGH`) and open/link the generated `*-qa.html` report.

## Engines

- `corridor`: Mobile or UAV `.las`/`.laz` to layered 3D DXF road planimetrics (no SBET required). Current corridor model: `prod-v6.2-multiclass`.
- `canopy` (aliases `forestry`, `canopylift-3d`): `.las`/`.laz` stands to individual-tree inventories.
- `thermal_pv`: Radiometric FLIR R-JPEG / Mavic 3T / thermal GeoTIFF to OBB DXF, GeoJSON, CSV, QA report.
- `gpr`: `.dzt`, `.dt1`, `.rd3`, or B-scan radargrams to 3D AC1015 profile DXF and hyperbola depth estimates (ASCE 38 QL-B aid).
- `sonar` (alias `bathy`): `.csv`, `.xyz`, `.tif`, `.laz` soundings to cleaned 3D DXF contours, shoal soundings, dredge cut/fill volumes.

## Standard Workflow

1. Run `nilabs doctor` (or call `nilabs_status`) to verify local engine health or cloud auth.
2. Call `nilabs_run_local` (or `nilabs_run_cloud` only if human-enabled) with `engine`, `input_path`, and `out_dir`.
3. Summarize the returned `artifacts`, `receipt` SHA-256 hashes, QA report path (`*-qa.html`), and the `caveat`.
"""


def _load_skill_text() -> str:
    repo_skill = Path(__file__).resolve().parents[2] / "skill" / "SKILL.md"
    if repo_skill.is_file():
        return repo_skill.read_text(encoding="utf-8")
    return DEFAULT_SKILL_MD


def install_agent(
    target: str,
    *,
    home: Path | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Install `SKILL.md` for Claude Code, Cursor, Antigravity, or all, and emit MCP config."""
    user_home = home or Path.home()
    if target == "all":
        selected = list(AGENT_SKILL_TARGETS.keys())
    elif target in AGENT_SKILL_TARGETS:
        selected = [target]
    else:
        raise ValueError(f"unsupported target: {target!r}")

    text = _load_skill_text()
    actions: list[dict[str, Any]] = []
    for name in selected:
        dest = user_home / AGENT_SKILL_TARGETS[name]
        if apply:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
        actions.append(
            {
                "agent": name,
                "skill_path": str(dest),
                "written": apply,
            }
        )

    return {
        "ok": True,
        "applied": apply,
        "actions": actions,
        "mcp_registration": {
            "claude_code": "claude mcp add nilabs -- nilabs mcp",
            "cursor_or_antigravity_json": {
                "mcpServers": {
                    "nilabs": {
                        "command": "nilabs",
                        "args": ["mcp"],
                    }
                }
            },
        },
        "note": "Pass --apply to write SKILL.md files. Cloud MCP remains disabled by default until a human runs `nilabs config set-cloud-mcp true`.",
    }
