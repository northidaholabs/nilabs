"""Zero-dependency stdlib HTTP client for NILabs local and hosted spatial APIs."""

from __future__ import annotations

import http.client
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nilabs import __version__
from nilabs.config import is_loopback_url

UPLOAD_CHUNK_BYTES = 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MAX_EXTRACT_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB decompression guard
USER_AGENT = f"nilabs-cli/{__version__}"
RECEIPT_SCHEMA = "nilabs-receipt/v1"
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
KEY_ID_RE = re.compile(r"^[a-f0-9]{12}$")

VALID_ENGINES = ("corridor", "canopy", "thermal_pv", "gpr", "sonar")
LOCAL_BUNDLE_ENGINES = ("all", "corridor", "canopy", "nilm", "corridor_nilm")
ENGINE_ALIASES = {
    "corridor": "corridor",
    "laz": "corridor",
    "lidar": "corridor",
    "canopy": "canopy",
    "forestry": "canopy",
    "canopylift": "canopy",
    "canopylift-3d": "canopy",
    "canopylift3d": "canopy",
    "thermal_pv": "thermal_pv",
    "thermal-pv": "thermal_pv",
    "thermal": "thermal_pv",
    "gpr": "gpr",
    "sonar": "sonar",
    "bathy": "sonar",
}
ENGINE_CHOICES = tuple(ENGINE_ALIASES)
ENGINE_CAVEATS = {
    "corridor": "CAD drafting aid only. Not a sealed survey. Review flagged low-confidence features before engineering use.",
    "canopy": "Forestry canopy and snag extraction aid only. Not a timber cruise or certified arborist assessment. Review flagged crowns and dead snags before field action.",
    "thermal_pv": "Thermal anomaly triage aid only. Not an IEC TS 62446-3 certified audit. Verify hotspots before O&M dispatch.",
    "gpr": "ASCE 38 Quality Level B drafting aid only. Does not replace QL-A potholing. Uncalibrated targets route to GPR_CONFIDENCE_LOW.",
    "sonar": "Bathymetric cleaning and drafting aid only. Not a certified hydrographic survey. Review BATHY_CONFIDENCE_LOW before dredging or navigation.",
}
ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
CORRIDOR_ADAPTER_SCHEMA = "nilabs-corridor-adapter/v1"
CANOPY_ADAPTER_SCHEMA = "nilabs-canopy-adapter/v1"
CURRENT_CORRIDOR_MODEL = "prod-v6.2-multiclass"


def normalize_engine(raw: str) -> str:
    key = raw.strip().lower()
    if key not in ENGINE_ALIASES:
        raise ValueError(
            f"unsupported engine {raw!r}; choose one of {', '.join(VALID_ENGINES)} "
            "(or alias 'bathy', 'forestry', or 'canopylift-3d')"
        )
    return ENGINE_ALIASES[key]


def normalize_adapter_name(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned in ("", "none"):
        return cleaned
    if cleaned.endswith(".canopy.adapt.json"):
        stem = cleaned[: -len(".canopy.adapt.json")]
    elif cleaned.endswith(".adapt.pt"):
        stem = cleaned[: -len(".adapt.pt")]
    else:
        stem = cleaned
    if not ADAPTER_NAME_RE.fullmatch(stem):
        raise ValueError(f"invalid adapter identifier: {raw!r}")
    return cleaned


class NilabsError(RuntimeError):
    """Base error for NILabs client failures."""


class NilabsAPIError(NilabsError):
    """HTTP error returned by the NILabs local or cloud API."""

    def __init__(self, status: int, message: str, body: dict[str, Any] | None = None) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.body = body or {}


@dataclass(frozen=True)
class RunResult:
    job_id: str
    engine: str
    execution: str
    zip_path: Path
    extract_dir: Path | None
    artifacts: dict[str, str | None]
    receipt: dict[str, Any] | None
    remaining_runs: int | None
    caveat: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": (self.receipt or {}).get("status", "ok"),
            "execution": self.execution,
            "engine": self.engine,
            "job_id": self.job_id,
            "zip_path": str(self.zip_path),
            "extract_dir": str(self.extract_dir) if self.extract_dir else None,
            "artifacts": self.artifacts,
            "remaining_runs": self.remaining_runs,
            "receipt": self.receipt,
            "caveat": self.caveat,
        }


def _origin(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlsplit(url)
    return parsed.scheme.lower(), parsed.netloc.lower()


def _validate_http_url(url: str, label: str) -> urllib.parse.SplitResult:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise NilabsError(f"unsafe or unsupported {label} URL scheme: {url!r}")
    return parsed


def _redact_url(url: str) -> str:
    """Drop query and fragment so presigned credentials never land in errors."""
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _allowed_upload_header(name: str) -> bool:
    low = name.strip().lower()
    return low == "content-type" or low.startswith("x-amz-")


def _is_safe_artifact_url(url: str) -> bool:
    """Presigned weight URLs must be https, except loopback HTTP used by local tests."""
    parsed = urllib.parse.urlsplit(url)
    if not parsed.hostname:
        return False
    scheme = parsed.scheme.lower()
    if scheme == "https":
        return True
    return scheme == "http" and is_loopback_url(url)


class _ArtifactRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow only safe artifact URLs and never forward Authorization."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        if not _is_safe_artifact_url(newurl):
            raise NilabsError("refusing unsafe artifact redirect")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            new_req.remove_header("Authorization")
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization when redirecting across origins, enforce http/https, and pin local runs to loopback."""

    def __init__(self, base_origin: tuple[str, str], *, require_loopback: bool = False) -> None:
        self._base_origin = base_origin
        self._require_loopback = require_loopback

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _validate_http_url(newurl, "redirect")
        if self._require_loopback and not is_loopback_url(newurl):
            raise NilabsError(f"local execution refused off-box redirect to {newurl!r}")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and _origin(newurl) != self._base_origin:
            new_req.remove_header("Authorization")
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _parse_error(raw: bytes, fallback: str) -> tuple[str, dict[str, Any]]:
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        text = raw.decode("utf-8", errors="replace").strip()
        return (text[:300] if text else fallback), {}
    if isinstance(doc, dict):
        return str(doc.get("error") or doc.get("message") or fallback), doc
    return fallback, {}


def extract_deliverable(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_extract_bytes: int = MAX_EXTRACT_BYTES,
) -> tuple[dict[str, str | None], dict[str, Any] | None]:
    """Safely extract a deliverable ZIP (blocking zip-slip and zip bombs) and parse top-level receipt.json."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    found: dict[str, str | None] = {
        "dxf": None,
        "geojson": None,
        "csv": None,
        "qa_json": None,
        "qa_html": None,
        "summary": None,
        "receipt": None,
        "gpkg": None,
        "las": None,
        "trees_json": None,
        "provenance": None,
        "qa_flags": None,
    }
    receipt: dict[str, Any] | None = None
    total_written = 0

    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except zipfile.BadZipFile as exc:
        raise NilabsError(f"corrupt deliverable ZIP: {exc}") from exc

    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member = Path(info.filename)
            if member.is_absolute() or ".." in member.parts or not member.parts:
                raise NilabsError(f"unsafe path in deliverable ZIP: {info.filename!r}")
            target = (root / member).resolve()
            if root != target and root not in target.parents:
                raise NilabsError(f"path escapes output dir: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_extract_bytes:
                        raise NilabsError(f"deliverable ZIP exceeds {max_extract_bytes} byte extraction limit")
                    dst.write(chunk)
            low = target.name.lower()
            if low.endswith(".dxf") and found["dxf"] is None:
                found["dxf"] = str(target)
            elif low.endswith(".geojson") and found["geojson"] is None:
                found["geojson"] = str(target)
            elif low.endswith(".csv") and found["csv"] is None:
                found["csv"] = str(target)
            elif low.endswith(".gpkg") and found["gpkg"] is None:
                found["gpkg"] = str(target)
            elif (low.endswith(".las") or low.endswith(".laz")) and found["las"] is None:
                found["las"] = str(target)
            elif low in ("trees.json",) and found["trees_json"] is None:
                found["trees_json"] = str(target)
            elif low == "provenance.json" and found["provenance"] is None:
                found["provenance"] = str(target)
            elif low == "qa_flags.json" and found["qa_flags"] is None:
                found["qa_flags"] = str(target)
            elif (low.endswith("-qa.json") or low == "qa.json") and found["qa_json"] is None:
                found["qa_json"] = str(target)
            elif (low.endswith("-qa.html") or low == "qa.html") and found["qa_html"] is None:
                found["qa_html"] = str(target)
            elif low in ("summary.txt", "summary.json") and found["summary"] is None:
                found["summary"] = str(target)
            elif info.filename == "receipt.json" and found["receipt"] is None:
                found["receipt"] = str(target)
                try:
                    parsed = json.loads(target.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict) and parsed.get("schema") == RECEIPT_SCHEMA:
                        receipt = parsed
                except (OSError, ValueError):
                    pass

    return found, receipt


class _JsonResponse(dict):
    """JSON object response that also keeps the HTTP status code."""

    http_status: int = 200


def _decode_json_response(raw: bytes, url: str, status: int) -> dict[str, Any]:
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        if status == 202 and not raw.strip():
            parsed = {}
        else:
            raise NilabsError(f"non-JSON response from {url}") from exc
    if not isinstance(parsed, dict):
        raise NilabsError(f"unexpected JSON response from {url}")
    result = _JsonResponse(parsed)
    result.http_status = status
    return result


class NilabsClient:
    """Thin stdlib HTTP client for NILabs local (`corridor.server`) and hosted (`/api/corridor`) APIs."""

    def __init__(
        self,
        base_url: str,
        *,
        execution: str,
        token: str | None = None,
        timeout_s: float = 60.0,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        _validate_http_url(base_url, "base")
        self.base_url = base_url.rstrip("/")
        self.execution = execution
        self.token = token.strip() if token else None
        self.timeout_s = timeout_s
        self.ssl_context = ssl_context
        handlers: list[Any] = [_SafeRedirectHandler(_origin(self.base_url), require_loopback=(execution == "local"))]
        if ssl_context is not None:
            handlers.append(urllib.request.HTTPSHandler(context=ssl_context))
        self._opener = urllib.request.build_opener(*handlers)

    def _same_origin(self, url: str) -> bool:
        return _origin(url) == _origin(self.base_url)

    def _json_request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        auth: bool = True,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raw_err = exc.read()
            msg, err_doc = _parse_error(raw_err, exc.reason or f"HTTP {exc.code}")
            raise NilabsAPIError(exc.code, msg, err_doc) from exc
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise NilabsError(f"cannot reach {self.execution} API at {self.base_url}: {reason}") from exc

        return _decode_json_response(raw, url, int(getattr(resp, "status", 200) or 200))

    def health(self) -> dict[str, Any]:
        return self._json_request("GET", "/health", auth=False)

    def me(self) -> dict[str, Any]:
        return self._json_request("GET", "/me", auth=True)

    def local_bundle(self, engine: str = "all", *, check: bool = False) -> dict[str, Any]:
        """GET /local-bundle for entitled air-gapped weight URLs.

        Uses the saved Bearer token (nilc_ API key or session token). A 403 body
        is raised as NilabsAPIError with the server payload intact.
        """
        raw_key = engine.strip().lower()
        if raw_key == "all":
            key = "all"
        else:
            try:
                key = normalize_engine(raw_key)
            except ValueError:
                key = raw_key
        if key not in LOCAL_BUNDLE_ENGINES:
            allowed = ", ".join(LOCAL_BUNDLE_ENGINES)
            raise NilabsError(f"unsupported local bundle engine {engine!r}; choose one of {allowed}")
        params = {"engine": key}
        if check:
            params["check"] = "1"
        query = urllib.parse.urlencode(params)
        return self._json_request("GET", f"/local-bundle?{query}", auth=True)

    def list_adapters(self) -> dict[str, Any]:
        """GET /adapters for portable corridor and canopy local-adapt deltas."""
        return self._json_request("GET", "/adapters", auth=True)

    def local_adapt(
        self,
        *,
        receipt: dict[str, Any],
        job_id: str | None = None,
        cloud_path: str | None = None,
        qa_flags: list[dict[str, Any]] | dict[str, Any] | None = None,
        adapter_name: str | None = None,
        activate: bool = True,
        job_type: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """POST /adapt for zero-cloud 1-click local adaptation. Local execution only."""
        if self.execution != "local":
            raise NilabsError("local-adapt is local-only and never contacts the cloud")
        if not is_loopback_url(self.base_url):
            raise NilabsError(f"local-adapt requires a loopback local URL; got {self.base_url!r}")
        if not isinstance(receipt, dict):
            raise NilabsError("receipt must be a JSON object")
        if not job_id and not cloud_path:
            raise NilabsError("either job_id or cloud_path is required")
        if job_id and not JOB_ID_RE.match(job_id):
            raise NilabsError(f"invalid job_id: {job_id!r}")
        body: dict[str, Any] = {"receipt": receipt, "activate": bool(activate)}
        if job_id:
            body["job_id"] = job_id
        if cloud_path:
            body["cloud_path"] = cloud_path
        if qa_flags is not None:
            body["qa_flags"] = qa_flags
        if adapter_name:
            body["adapter_name"] = normalize_adapter_name(adapter_name)
        if job_type:
            body["job_type"] = normalize_engine(job_type)
        if extra:
            for key, value in extra.items():
                if value is not None:
                    body[key] = value
        return self._json_request("POST", "/adapt", body, auth=True)

    def _download_request_headers(self, download_url: str) -> dict[str, str]:
        headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
        # Presigned S3 URLs are cross-origin. Never attach the nilc_ bearer there.
        if self.token and self._same_origin(download_url):
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    @contextmanager
    def open_download(self, download_url: str) -> Iterator[Any]:
        """Open a streaming HTTP GET. Caller reads the body and closes via this context."""
        _validate_http_url(download_url, "download")
        if not _is_safe_artifact_url(download_url):
            raise NilabsError(f"artifact url must use https: {_redact_url(download_url)!r}")
        if self.execution == "local" and not is_loopback_url(download_url):
            raise NilabsError(f"local execution refused off-box download_url: {_redact_url(download_url)!r}")
        req = urllib.request.Request(
            download_url,
            headers=self._download_request_headers(download_url),
            method="GET",
        )
        handlers: list[Any] = [_ArtifactRedirectHandler()]
        if self.ssl_context is not None:
            handlers.append(urllib.request.HTTPSHandler(context=self.ssl_context))
        opener = urllib.request.build_opener(*handlers)
        try:
            resp = opener.open(req, timeout=self.timeout_s)
        except urllib.error.HTTPError as exc:
            raw_err = exc.read()
            msg, err_doc = _parse_error(raw_err, exc.reason or f"HTTP {exc.code}")
            raise NilabsAPIError(exc.code, msg, err_doc) from exc
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            reason = getattr(exc, "reason", None)
            detail = exc.__class__.__name__ if reason is None else str(reason)
            if any(marker in detail for marker in ("?", "X-Amz-", "Signature=", "sig=")):
                detail = exc.__class__.__name__
            raise NilabsError(f"download failed for {_redact_url(download_url)}: {detail}") from exc
        try:
            yield resp
        finally:
            resp.close()

    def request_code(self, email: str) -> dict[str, Any]:
        return self._json_request("POST", "/code", {"email": email}, auth=False)

    def verify_code(self, email: str, code: str) -> dict[str, Any]:
        return self._json_request(
            "POST",
            "/verify",
            {"email": email, "code": code, "return_token": True},
            auth=False,
        )

    def create_api_key(self, *, label: str = "", ttl_days: int = 90) -> dict[str, Any]:
        return self._json_request("POST", "/keys", {"label": label, "ttl_days": ttl_days}, auth=True)

    def list_api_keys(self) -> dict[str, Any]:
        return self._json_request("GET", "/keys", auth=True)

    def revoke_api_key(self, key_id: str) -> dict[str, Any]:
        if not KEY_ID_RE.fullmatch(key_id):
            raise NilabsError(f"invalid key_id: {key_id!r}")
        return self._json_request("DELETE", f"/keys/{urllib.parse.quote(key_id, safe='')}", auth=True)

    def _upload_file(self, upload_url: str, file_path: Path, extra_headers: dict[str, str] | None = None) -> None:
        parsed = _validate_http_url(upload_url, "upload")
        if self.execution == "local" and not is_loopback_url(upload_url):
            raise NilabsError(f"local execution refused off-box upload_url: {upload_url!r}")
        size = file_path.stat().st_size
        headers = {
            "User-Agent": USER_AGENT,
            "Content-Length": str(size),
            "Content-Type": "application/octet-stream",
        }
        if extra_headers:
            for k, v in extra_headers.items():
                ks = str(k)
                if _allowed_upload_header(ks):
                    headers[ks] = str(v)
        # Never leak Bearer token to cross-origin presigned S3 upload URLs.
        if self.token and self._same_origin(upload_url):
            headers["Authorization"] = f"Bearer {self.token}"

        conn: http.client.HTTPConnection
        if parsed.scheme.lower() == "https":
            conn = http.client.HTTPSConnection(
                parsed.hostname or "", parsed.port or 443, timeout=self.timeout_s, context=self.ssl_context
            )
        else:
            conn = http.client.HTTPConnection(parsed.hostname or "", parsed.port or 80, timeout=self.timeout_s)
        target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        try:
            conn.putrequest("PUT", target)
            for k, v in headers.items():
                conn.putheader(k, v)
            conn.endheaders()
            remaining = size
            with file_path.open("rb") as fh:
                while remaining > 0:
                    chunk = fh.read(min(UPLOAD_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    try:
                        conn.send(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    remaining -= len(chunk)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status < 200 or resp.status >= 300:
                msg, err_doc = _parse_error(raw, resp.reason or f"HTTP {resp.status}")
                raise NilabsAPIError(resp.status, msg, err_doc)
        except NilabsAPIError:
            raise
        except (http.client.HTTPException, OSError, ValueError) as exc:
            raise NilabsError(f"upload failed: {exc}") from exc
        finally:
            conn.close()

    def _download_file(self, download_url: str, dest: Path) -> None:
        _validate_http_url(download_url, "download")
        if self.execution == "local" and not is_loopback_url(download_url):
            raise NilabsError(f"local execution refused off-box download_url: {download_url!r}")
        headers = {"User-Agent": USER_AGENT}
        if self.token and self._same_origin(download_url):
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(download_url, headers=headers, method="GET")
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                with part.open("wb") as fh:
                    while True:
                        chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        fh.write(chunk)
            part.replace(dest)
        except urllib.error.HTTPError as exc:
            part.unlink(missing_ok=True)
            raw_err = exc.read()
            msg, err_doc = _parse_error(raw_err, exc.reason or f"HTTP {exc.code}")
            raise NilabsAPIError(exc.code, msg, err_doc) from exc
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            part.unlink(missing_ok=True)
            raise NilabsError(f"download failed: {exc}") from exc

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
        job_type = normalize_engine(engine)
        if not input_path.is_file():
            raise NilabsError(f"input file not found: {input_path}")
        size = input_path.stat().st_size
        if size <= 0:
            raise NilabsError(f"input file is empty: {input_path}")

        create_body: dict[str, Any] = {
            "job_type": job_type,
            "filename": input_path.name,
            "size_bytes": size,
        }
        if options:
            create_body["options"] = options

        created = self._json_request("POST", "/jobs", create_body)
        job_id = str(created.get("job_id") or "")
        if not JOB_ID_RE.match(job_id):
            raise NilabsError(f"invalid job_id returned by server: {job_id!r}")
        upload_url = str(created.get("upload_url") or "")
        if not upload_url:
            raise NilabsError("server response missing upload_url")
        upload_headers = created.get("headers") if isinstance(created.get("headers"), dict) else None

        self._upload_file(upload_url, input_path, extra_headers=upload_headers)
        started = self._json_request("POST", f"/jobs/{job_id}/start", {})
        remaining = started.get("remaining_runs")

        deadline = time.monotonic() + timeout_s
        job_status: dict[str, Any] = started
        while True:
            state = str(job_status.get("state", ""))
            if state == "finished":
                break
            if state == "failed":
                raise NilabsError(f"job {job_id} failed: {job_status.get('error') or 'processing failed'}")
            if time.monotonic() >= deadline:
                raise NilabsError(f"job {job_id} timed out after {timeout_s:.0f}s (last state: {state})")
            time.sleep(poll_s)
            job_status = self._json_request("GET", f"/jobs/{job_id}")

        download_url = str(job_status.get("download_url") or "")
        if not download_url:
            raise NilabsError("finished job response missing download_url")
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / f"{job_id}-{job_type}-deliverable.zip"
        self._download_file(download_url, zip_path)
        artifacts, zip_receipt = extract_deliverable(zip_path, out_dir)
        receipt = zip_receipt or (job_status.get("receipt") if isinstance(job_status.get("receipt"), dict) else None)
        return RunResult(
            job_id=job_id,
            engine=job_type,
            execution=self.execution,
            zip_path=zip_path,
            extract_dir=out_dir,
            artifacts=artifacts,
            receipt=receipt,
            remaining_runs=remaining if isinstance(remaining, int) else None,
            caveat=ENGINE_CAVEATS[job_type],
        )
