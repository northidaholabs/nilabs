# NILabs (`nilabs`) — Local & Cloud Spatial-to-CAD CLI and MCP Server

Zero-dependency Python CLI and stdio MCP server for **North Idaho Labs (NILabs)** deterministic spatial-to-CAD engines:

- **`corridor`** — Mobile/UAV `.las`/`.laz` → layered 3D DXF road planimetrics (no SBET required)
- **`thermal_pv`** — Radiometric FLIR / Mavic 3T / thermal GeoTIFF → OBB DXF, GeoJSON, CSV, QA report
- **`gpr`** — `.dzt`, `.dt1`, `.rd3`, or B-scan radargrams → 3D profile DXF + hyperbola depth estimates
- **`sonar`** *(alias `bathy`)* — Bathymetry `.csv`/`.xyz`/`.tif`/`.laz` → cleaned 3D DXF contours & dredge volumes

Works on **Windows, macOS (Apple Silicon & Intel), and Linux** with zero third-party Python dependencies.

## Quickstart

```bash
# 1-line install (Linux / macOS)
curl -fsSL https://northidaholabs.com/install.sh | sh

# 1-line install (Windows PowerShell — also creates Desktop\NILabs watch-folder launchers)
irm https://northidaholabs.com/install.ps1 | iex

# Or install directly via pipx / uv
pipx install git+https://github.com/northidaholabs/nilabs.git

# Self-test runtime, local engine, cloud auth, and agent skills
nilabs doctor

# Option A: Run strictly on your local air-gapped NILabs container
nilabs config set-local http://127.0.0.1:8787/api/corridor --token <your-token>
nilabs run corridor road_clip.laz --local --out ./out

# Option B: Run explicitly on the hosted NILabs cloud GPU worker (3 free runs via email OTP)
nilabs auth --email you@company.com --create-key --label workstation
nilabs run corridor road_clip.laz --cloud --out ./out

# Option C: Zero-CLI drop folder for CAD techs (moves outputs to Outbox, processed/failed in Inbox)
nilabs watch corridor ~/NILabs/Inbox --out ~/NILabs/Outbox --local
```

## Using with Local AI Agents (Claude Code, Cursor, Antigravity, Ollama)

One command installs `SKILL.md` and prints the exact MCP registration snippet:
```bash
nilabs install-agent all --apply
claude mcp add nilabs -- nilabs mcp
```
Or point any agent at the hosted skill: `https://northidaholabs.com/skill.md`.

### Security Boundary
- `nilabs_run_local` **never** falls back to the cloud.
- `nilabs_run_cloud` is **disabled by default** to prevent prompt-injection exfiltration of sensitive/NDA files. A human must explicitly run:
  ```bash
  nilabs config set-cloud-mcp true
  ```
- Every run outputs a structured JSON envelope and SHA-256 `receipt.json` alongside the DXF/GeoJSON/QA HTML artifacts.

## Claim Honesty
All NILabs outputs are CAD drafting and triage aids meant for review by a licensed surveyor, hydrographer, thermographer, or SUE engineer — not a sealed survey or certified audit.

## License
The Apache-2.0 license applies only to the `nilabs` CLI client. North Idaho Labs' trained model weights and local engine are proprietary and covered by a separate commercial license.
