"""Zero-CLI drop-folder watcher (`nilabs watch`) for Windows/macOS/Linux survey shops."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from nilabs.client import NilabsClient, NilabsError, normalize_engine

ENGINE_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "corridor": (".las", ".laz"),
    "canopy": (".las", ".laz"),
    "thermal_pv": (".jpg", ".jpeg", ".tif", ".tiff", ".zip"),
    "gpr": (".dzt", ".dt1", ".rd3", ".png", ".jpg", ".jpeg"),
    "sonar": (".csv", ".xyz", ".tif", ".tiff", ".las", ".laz"),
}

IGNORED_SUFFIXES = (".tmp", ".part", ".crdownload", ".partial")


def _unique_dest(directory: Path, name: str) -> Path:
    dest = directory / name
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    idx = 1
    while True:
        cand = directory / f"{stem}-{idx}{suffix}"
        if not cand.exists():
            return cand
        idx += 1


def _matching_files(inbox: Path, exts: tuple[str, ...]) -> list[Path]:
    out: list[Path] = []
    for entry in sorted(inbox.iterdir()):
        if not entry.is_file():
            continue
        if entry.name.startswith("."):
            continue
        lower = entry.name.lower()
        if any(lower.endswith(bad) for bad in IGNORED_SUFFIXES):
            continue
        if entry.suffix.lower() in exts:
            out.append(entry)
    return out


def watch_folder(
    engine: str,
    inbox: Path,
    outbox: Path,
    client: NilabsClient,
    *,
    options: dict[str, Any] | None = None,
    interval_s: float = 5.0,
    once: bool = False,
    poll_s: float = 2.0,
    timeout_s: float = 3600.0,
) -> list[dict[str, Any]]:
    """Watch `inbox` for sensor files, run `client.run`, and route processed/failed files."""
    norm_engine = normalize_engine(engine)
    exts = ENGINE_EXTENSIONS[norm_engine]
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)
    processed_dir = inbox / "processed"
    failed_dir = inbox / "failed"

    events: list[dict[str, Any]] = []
    while True:
        files = _matching_files(inbox, exts)
        for src in files:
            job_out = outbox / src.stem
            if job_out.exists():
                job_out = _unique_dest(outbox, src.stem)
            try:
                res = client.run(
                    norm_engine,
                    src,
                    job_out,
                    options=options,
                    poll_s=poll_s,
                    timeout_s=timeout_s,
                )
                processed_dir.mkdir(parents=True, exist_ok=True)
                archived = _unique_dest(processed_dir, src.name)
                shutil.move(str(src), str(archived))
                event = {
                    "ok": True,
                    "engine": norm_engine,
                    "input": str(src.name),
                    "archived": str(archived),
                    "out_dir": str(job_out),
                    "job_id": res.job_id,
                    "artifacts": res.artifacts,
                }
            except (NilabsError, OSError, ValueError) as exc:
                failed_dir.mkdir(parents=True, exist_ok=True)
                archived = _unique_dest(failed_dir, src.name)
                if src.exists():
                    shutil.move(str(src), str(archived))
                err_file = archived.with_name(f"{archived.name}.error.txt")
                err_file.write_text(f"{exc}\n", encoding="utf-8")
                event = {
                    "ok": False,
                    "engine": norm_engine,
                    "input": str(src.name),
                    "archived": str(archived),
                    "error_file": str(err_file),
                    "error": str(exc),
                }
            events.append(event)
            print(json.dumps(event), flush=True)
        if once:
            break
        try:
            time.sleep(max(interval_s, 0.2))
        except KeyboardInterrupt:
            print(json.dumps({"event": "watch_stopped"}), file=sys.stderr, flush=True)
            break
    return events
