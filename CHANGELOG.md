# Changelog

## 0.2.2

- Upgrade `server.json` to the Official MCP Registry `2025-12-11` schema (`io.github.northidaholabs/nilabs`), add `registryBaseUrl` and `runtimeHint: "uvx"`, and include `<!-- mcp-name: io.github.northidaholabs/nilabs -->` in `README.md` for PyPI ownership verification.
- Add `smithery.yaml` for Smithery indexing.
- Automate Official MCP Registry publishing via GitHub Actions OIDC (`mcp-publisher login github-oidc`) after PyPI Trusted Publishing.

## 0.2.1

- Add `nilabs install-local --engine nilm` for SHA-256 verified download and atomic unpack of buyer-watermarked `.nilm` weights + Ed25519-signed `nilabs.lic` directly into PointCloudCraft (`~/.local/share/pointcloudcraft/models/`) and `~/.config/nilabs/nilabs.lic` (`0600`).
- Reject plaintext `.onnx`/`.pt`/`.pth` files, symlinks, or traversal paths inside `.nilm` bundles before writing, and handle `202` pending fulfillment cleanly.

## 0.2.0

- Add the `canopy` engine (aliases `forestry`, `canopylift-3d`) for CanopyLift-3D forestry workflows.
- Add zero-cloud `nilabs local-adapt` and `nilabs adapters`, plus MCP tools `nilabs_local_adapt` and `nilabs_list_adapters`.
- Add zero-Docker ONNX inspect, verify, and optional CPU inference for corridor `prod-v6.2-multiclass` graphs.
- Keep existing 0.1.0 commands (`corridor`, `thermal_pv`, `gpr`, `sonar`/`bathy`) unchanged.
- Publish `0.2.0` to PyPI from a `v0.2.0` tag through trusted publishing.

## 0.1.0

- First public release of the nilabs CLI and MCP server.
