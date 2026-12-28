# NILabs (`nilabs`): Local and Cloud Spatial CLI and MCP Server

Zero-dependency Python CLI and stdio MCP server for **North Idaho Labs (NILabs)** deterministic spatial engines:

- **`corridor`**: Mobile/UAV `.las`/`.laz` to layered 3D DXF road planimetrics (no SBET required). Live corridor weights use `prod-v6.2-multiclass`.
- **`canopy`** *(aliases `forestry`, `canopylift-3d`)*: Forestry and canopy workflows. `.las`/`.laz` stands to individual-tree inventories (`trees.gpkg`, `trees.csv`, `trees.json`, segmented LAS, DXF) with CanopyLift-3D conventions.
- **`thermal_pv`**: Radiometric FLIR / Mavic 3T / thermal GeoTIFF to OBB DXF, GeoJSON, CSV, QA report.
- **`gpr`**: `.dzt`, `.dt1`, `.rd3`, or B-scan radargrams to 3D profile DXF and hyperbola depth estimates.
- **`sonar`** *(alias `bathy`)*: Bathymetry `.csv`/`.xyz`/`.tif`/`.laz` to cleaned 3D DXF contours and dredge volumes.

Works on **Windows, macOS (Apple Silicon and Intel), and Linux** with zero required third-party Python dependencies. Optional ONNX inference uses `onnxruntime` when installed (`pip install 'nilabs[onnx]'`).

## Quickstart

```bash
# 1-line install (Linux / macOS)
curl -fsSL https://northidaholabs.com/install.sh | sh

# 1-line install (Windows PowerShell; also creates Desktop\NILabs watch-folder launchers)
irm https://northidaholabs.com/install.ps1 | iex

# Or install directly via pipx / uv
pipx install git+https://github.com/northidaholabs/nilabs.git

# Self-test runtime, local engine, cloud auth, ONNX bundle, and agent skills
nilabs doctor

# Option A: Run strictly on your local air-gapped NILabs engine
nilabs config set-local http://127.0.0.1:8787/api/corridor --token <your-token>
nilabs run corridor road_clip.laz --local --out ./out
nilabs run forestry stand.laz --local --out ./out

# Option B: Run explicitly on the hosted NILabs cloud GPU worker (3 free runs via email OTP)
nilabs auth --email you@company.com --create-key --label workstation
nilabs run corridor road_clip.laz --cloud --out ./out

# Option C: Zero-CLI drop folder for CAD techs (moves outputs to Outbox, processed/failed in Inbox)
nilabs watch corridor ~/NILabs/Inbox --out ~/NILabs/Outbox --local
```

## Local adaptation

After a surveyor accepts or rejects features in PointCloudCraft, adapt the local model on this machine:

```bash
nilabs local-adapt --local --job-id <job_id> --receipt ./out/receipt.json --qa-flags ./out/qa_flags.json
nilabs adapters --local
nilabs run corridor next_mile.laz --local --out ./out --adapter firm-north
```

`local-adapt` talks only to a loopback engine URL. It never uploads clouds or receipts.

## Zero-Docker ONNX

Corridor `prod-v6.2-multiclass` graphs export as `corridor-ground.onnx`, `corridor-vert.onnx`, and `model-manifest.json` (`nilabs-corridor-onnx/v1`). Inspect and verify those files with the stdlib. CPU inference needs optional `onnxruntime`.

```bash
nilabs onnx status
nilabs onnx inspect --dir ~/.nilabs/models/onnx
nilabs onnx verify --dir ~/.nilabs/models/onnx
nilabs onnx infer --dir ~/.nilabs/models/onnx --input tile.npy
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
- `nilabs_local_adapt` and `nilabs_list_adapters` stay on the loopback engine.
- Every run outputs a structured JSON envelope and SHA-256 `receipt.json` alongside the DXF/GeoJSON/QA HTML artifacts.

## Claim Honesty
All NILabs outputs are CAD drafting, forestry inventory, and triage aids meant for review by a licensed surveyor, forester, hydrographer, thermographer, or SUE engineer. They are not a sealed survey, timber cruise, or certified audit.

## License
The Apache-2.0 license applies only to the `nilabs` CLI client. North Idaho Labs' trained model weights and local engine are proprietary and covered by a separate commercial license.

<!-- mcp-name: io.github.northidaholabs/nilabs -->
