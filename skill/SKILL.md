---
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
- `canopy` (aliases `forestry`, `canopylift-3d`): `.las`/`.laz` stands to individual-tree inventories (`trees.gpkg`, CSV, JSON, segmented LAS, DXF).
- `thermal_pv`: Radiometric FLIR R-JPEG / Mavic 3T / thermal GeoTIFF to OBB DXF, GeoJSON, CSV, QA report.
- `gpr`: `.dzt`, `.dt1`, `.rd3`, or B-scan radargrams to 3D AC1015 profile DXF and hyperbola depth estimates (ASCE 38 QL-B aid).
- `sonar` (alias `bathy`): `.csv`, `.xyz`, `.tif`, `.laz` soundings to cleaned 3D DXF contours, shoal soundings, dredge cut/fill volumes.

## Local adaptation and ONNX

- `nilabs_local_adapt` runs zero-cloud 1-click adaptation from a PointCloudCraft receipt on the loopback engine.
- `nilabs_list_adapters` lists active corridor (`*.adapt.pt`) and canopy (`*.canopy.adapt.json`) adapters.
- `nilabs_onnx_status` and `nilabs_onnx_infer` inspect and, when `onnxruntime` is installed, run corridor ONNX graphs without Docker.

## Standard Workflow

1. Call `nilabs_status` to check whether the local engine is running.
2. Call `nilabs_run_local` (or `nilabs_run_cloud` only if human-enabled) with `engine`, `input_path`, and `out_dir`.
3. Summarize the returned `artifacts`, `receipt` SHA-256 hashes, QA report path (`*-qa.html`), and the `caveat`.
