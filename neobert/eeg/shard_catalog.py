"""Shard catalog for local mirrors and the public ModelScope repository API.

The catalog exposes the small interface consumed by :class:`GrowingProducer`:

* :meth:`ShardCatalog.poll` discovers complete dataset batches and pins a revision.
* :meth:`ShardCatalog.metadata` loads and verifies ``build_meta`` / splits /
  shard index / recordings.
* :meth:`ShardCatalog.fetch` atomically stages a file locally or over HTTP.

Authentication is optional: a ModelScope bearer token is sent only over HTTPS to
trusted ModelScope domains and stripped on cross-origin redirects, HTTPS->HTTP
downgrades are refused, and only http(s) schemes are allowed.  Manifest-last
publishing treats ``build_meta.json`` as the commit marker that becomes visible
only after all payload and metadata files are already committed remotely.

Local mirrors contain ``corpus/<dataset>/`` roots written by
:class:`neobert.eeg.shards.ShardWriter`; remote discovery follows the ModelScope
dataset API and resolves files through
``/datasets/<repo>/resolve/<revision>/<path>``.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import http.client
import io
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger("neobert.eeg.shard_catalog")

__all__ = [
    "ShardCatalog",
    "CatalogError",
    "RetryableCatalogError",
    "RemoteNotFoundError",
    "IncompleteBatchError",
    "RedirectSecurityError",
    "SafeRedirectHandler",
    "resolve_modelscope_token",
    "plan_manifest_last_phases",
    "upload_manifest_last",
    "audit_mirror",
    "seal_mirror",
    "main",
]

_CHUNK = 1 << 20
_PARTIAL_STATES = {"partial", "interrupted", "pending", "running", "failed", "incomplete", "uploading"}
_PARTIAL_MARKERS = ("INTERRUPTED", "PARTIAL", ".partial", "upload.part", "READY.part")
_SENSITIVE_HEADERS = frozenset({"authorization", "cookie", "x-auth-token", "x-access-token"})
_DEFAULT_TRUSTED_DOMAINS = ("modelscope.cn",)
_ORIGINAL_URLOPEN = urllib.request.urlopen


class CatalogError(RuntimeError):
    """Catalog discovery/fetch failure."""


class RetryableCatalogError(CatalogError):
    """Transient HTTP/network/business failure; back off and retry later."""


class IncompleteBatchError(CatalogError):
    """Manifest visible but referenced files not yet committed (still uploading)."""


class CatalogAccessError(CatalogError):
    """Authorization or permanent HTTP failure; operator action required."""


class RedirectSecurityError(CatalogError):
    """Non-retryable URL scheme / redirect security policy violation."""


class RemoteNotFoundError(CatalogError):
    """Remote object returned HTTP 404."""

    status_code = 404


def _strip_sensitive_headers(req: urllib.request.Request) -> None:
    for holder in (getattr(req, "headers", {}), getattr(req, "unredirected_hdrs", {})):
        for key in list(holder.keys()):
            if str(key).lower() in _SENSITIVE_HEADERS:
                holder.pop(key, None)


def _url_origin(parsed: urllib.parse.SplitResult) -> Tuple[str, str, Optional[int]]:
    scheme = parsed.scheme.lower()
    default_port = 443 if scheme == "https" else (80 if scheme == "http" else None)
    port = parsed.port if parsed.port is not None else default_port
    return scheme, (parsed.hostname or "").lower().rstrip("."), port


def resolve_modelscope_token(source: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """Resolve ModelScope bearer token from public config or standard env vars.

    Precedence: ``source.token`` > ``source.auth.token`` > ``source.token_env`` /
    ``source.auth.token_env`` env var > ``MODELSCOPE_API_TOKEN`` env > ``MS_TOKEN``
    env.  Never logs or returns token fragments.
    """
    cfg = dict(source or {})
    auth = cfg.get("auth") if isinstance(cfg.get("auth"), Mapping) else {}
    for value in (cfg.get("token"), auth.get("token")):
        if isinstance(value, str) and value.strip():
            return value.strip()
    token_env = cfg.get("token_env") or auth.get("token_env")
    env_names: List[str] = []
    if token_env and str(token_env).strip():
        env_names.append(str(token_env).strip())
    env_names.extend(["MODELSCOPE_API_TOKEN", "MS_TOKEN"])
    for name in env_names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    return None


def _is_trusted_auth_host(host: Optional[str], trusted_domains: Iterable[str]) -> bool:
    h = str(host or "").lower().rstrip(".")
    if not h:
        return False
    for raw_domain in trusted_domains:
        domain = str(raw_domain).strip().lower().lstrip("*").lstrip(".").rstrip(".")
        if domain and (h == domain or h.endswith("." + domain)):
            return True
    return False


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTP(S)-only redirect handler with cross-origin credential stripping.

    - Never follows redirects to non-http(s) schemes (``file:``, ``ftp:``, ...).
    - Never follows ``https://`` -> ``http://`` downgrades unless explicitly
      allowed by public config (and strips credentials even then).
    - On cross-origin redirects (scheme, host, or effective port changes) strips
      ``Authorization`` / ``Cookie`` / token headers while keeping normal headers
      such as ``User-Agent``, ``Accept`` and ``Range``.
    - Caps total redirect hops and per-URL repeat count.
    """

    def __init__(
        self,
        *,
        max_redirects: int = 10,
        max_repeats: int = 4,
        allow_insecure_redirect: bool = False,
    ) -> None:
        super().__init__()
        self.max_redirections = max(1, int(max_redirects))
        self.max_repeats = max(1, int(max_repeats))
        self.allow_insecure_redirect = bool(allow_insecure_redirect)

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        src = urllib.parse.urlsplit(req.full_url)
        dst = urllib.parse.urlsplit(newurl)
        if src.scheme.lower() not in ("http", "https") or dst.scheme.lower() not in ("http", "https"):
            raise RedirectSecurityError(
                f"redirect scheme not allowed: {src.scheme!r} -> {dst.scheme!r} ({newurl})"
            )
        is_downgrade = src.scheme.lower() == "https" and dst.scheme.lower() == "http"
        if is_downgrade and not self.allow_insecure_redirect:
            raise RedirectSecurityError(
                f"refusing HTTPS->HTTP downgrade redirect: {req.full_url} -> {newurl}"
            )
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return None
        cross_origin = _url_origin(src) != _url_origin(dst)
        if cross_origin or is_downgrade or dst.scheme.lower() != "https":
            _strip_sensitive_headers(new)
        return new

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        location = None
        if hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).lower() in ("location", "uri") and value:
                    location = value
                    break
        if not location:
            return None
        target = urllib.parse.urljoin(req.full_url, str(location).strip()).replace(" ", "%20")
        parsed = urllib.parse.urlsplit(target)
        if parsed.scheme.lower() not in ("http", "https"):
            raise RedirectSecurityError(f"redirect to disallowed URL scheme: {target!r}")
        hops = int(getattr(req, "_safe_redirect_hops", 0)) + 1
        if hops > self.max_redirections:
            raise RedirectSecurityError(
                f"redirect limit exceeded ({self.max_redirections} hops) at {target}"
            )
        new = self.redirect_request(req, fp, code, msg, headers, target)
        if new is None:
            return None
        visited = dict(getattr(req, "_safe_redirect_urls", {}))
        visited[target] = int(visited.get(target, 0)) + 1
        if visited[target] > self.max_repeats:
            raise RedirectSecurityError(f"redirect loop detected at {target}")
        new._safe_redirect_hops = hops
        new._safe_redirect_urls = visited
        try:
            fp.read()
            fp.close()
        except Exception:
            pass
        timeout = getattr(req, "timeout", None)
        return self.parent.open(new, timeout=60.0 if timeout is None else timeout)

    http_error_301 = http_error_302
    http_error_303 = http_error_302
    http_error_307 = http_error_302
    http_error_308 = http_error_302


def _retry_after_seconds(exc: BaseException) -> Optional[float]:
    headers = getattr(exc, "headers", None) or getattr(exc, "hdrs", None)
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After") or headers.get("retry-after")
    except Exception:
        return None
    if raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


# ---------------------------------------------------------------------------
# small helpers


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_rel(value: str) -> str:
    rel = str(value).replace("\\", "/").lstrip("/")
    parts = Path(rel).parts
    if not rel or any(part in ("..", ".", "") for part in parts):
        raise CatalogError(f"invalid relative path: {value!r}")
    return rel


def _fmt_for(path: str, meta: Optional[Mapping[str, Any]] = None) -> str:
    if meta and meta.get("manifest_format") in ("parquet", "jsonl"):
        return str(meta["manifest_format"])
    return "parquet" if str(path).lower().endswith(".parquet") else "jsonl"


def _read_table_path(path: Path, fmt: str) -> List[Dict[str, Any]]:
    if fmt == "jsonl":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise CatalogError(f"pyarrow is required to read {path}") from exc
    table = pq.read_table(path)
    return [] if table.num_rows == 0 else table.to_pylist()


def _read_table_bytes(data: bytes, fmt: str, name: str) -> List[Dict[str, Any]]:
    if fmt == "jsonl":
        rows: List[Dict[str, Any]] = []
        for line in data.decode("utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise CatalogError(f"pyarrow is required to read {name}") from exc
    table = pq.read_table(io.BytesIO(data))
    return [] if table.num_rows == 0 else table.to_pylist()


def _read_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _entry_size(entry: Mapping[str, Any]) -> Optional[int]:
    for key in ("size", "Size", "file_size", "FileSize", "length", "Length"):
        value = entry.get(key)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    return None


def _entry_sha(entry: Mapping[str, Any]) -> Optional[str]:
    for key in ("sha256", "Sha256", "SHA256", "hash", "Hash", "content_sha256"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            digest = value.strip().strip('"')
            if ":" in digest:
                digest = digest.split(":", 1)[1]
            return digest.lower()
    lfs = entry.get("lfs") or entry.get("Lfs")
    if isinstance(lfs, Mapping):
        return _entry_sha(lfs)
    return None


def _entry_path(entry: Mapping[str, Any], default_prefix: str = "") -> Optional[str]:
    for key in ("Path", "path", "FullPath", "full_path", "FilePath", "Name", "name"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            path = value.strip().replace("\\", "/").lstrip("/")
            if default_prefix and not path.startswith(default_prefix.rstrip("/") + "/"):
                path = f"{default_prefix.rstrip('/')}/{path}"
            return path
    return None


def _is_dir_entry(entry: Mapping[str, Any]) -> bool:
    kind = str(entry.get("Type") or entry.get("type") or entry.get("kind") or "").lower()
    if kind in ("tree", "dir", "directory", "folder"):
        return True
    return bool(entry.get("IsDir") or entry.get("is_dir") or entry.get("isdir"))


def _parse_report_status(payload: Any) -> Tuple[str, Optional[str]]:
    if not isinstance(payload, Mapping):
        return "partial", "ingest_report.json is not a JSON object"
    status = str(payload.get("status") or "").lower()
    if not status:
        return "partial", "ingest_report.json has no status"
    if payload.get("interrupted") or payload.get("partial") is True:
        return status if status in _PARTIAL_STATES else "partial", "report marks partial/interrupted"
    if status != "ok" or status in _PARTIAL_STATES:
        return status, f"ingest_report status is {status!r}"
    if payload.get("errors"):
        return "partial", "ingest_report contains errors"
    return "ok", None


def _report_verified_consistent(payload: Mapping) -> bool:
    """True when the report proves the written shard corpus is exactly what its
    sealed metadata claims, even though the ingest stream itself was partial.

    Record-level errors (``prep_failed`` upstream rejects, unknown electrodes,
    QC rejections) never enter the shards — they only reduce coverage.  What
    would make a partial corpus dangerous is metadata/shard divergence, and
    ``verify_shard_corpus`` equality (windows and recordings) rules that out:
    the writer finalized cleanly and the post-hoc verifier re-counted the same
    totals from the sealed files.  Such a corpus is admissible training data;
    rejecting it discards verified bytes over a coverage-only caveat.
    """
    counts = payload.get("counts")
    verified = payload.get("verified")
    if not isinstance(counts, Mapping) or not isinstance(verified, Mapping):
        return False
    vcounts = verified.get("counts")
    if not isinstance(vcounts, Mapping):
        return False
    for key in ("windows", "recordings"):
        want = counts.get(key)
        got = vcounts.get(key)
        if not isinstance(want, int) or not isinstance(got, int):
            return False
        if want <= 0 or want != got:
            return False
    return True


def _check_local_report(root: Path) -> Tuple[bool, str, Optional[str]]:
    report_path = root / "ingest_report.json"
    if report_path.is_file():
        try:
            status, reason = _parse_report_status(_read_json_file(report_path))
        except Exception as exc:
            return False, "partial", f"unreadable ingest_report.json: {exc}"
        if status != "ok":
            return False, status, reason
    for marker in ("INTERRUPTED", "PARTIAL", ".partial", "upload.part", "READY.part"):
        if (root / marker).exists():
            return False, "partial", f"marker {marker} present"
    return True, "ok", None


def _file_exists_nonempty(path: Path, expected_size: Optional[int] = None) -> Optional[str]:
    if not path.is_file():
        return f"missing file {path.name}"
    size = path.stat().st_size
    if expected_size is not None and size != int(expected_size):
        return f"size mismatch for {path.name}: {size} != {expected_size}"
    if size <= 0:
        return f"empty file {path.name}"
    return None


# ---------------------------------------------------------------------------
# catalog


class ShardCatalog:
    """Discover, verify and fetch layer2_v2 shard batches."""

    def __init__(self, source: Mapping[str, Any], cache_dir: Path):
        self.source = dict(source or {})
        self.cache_dir = Path(cache_dir)
        self.kind = str(self.source.get("kind", "modelscope_shards"))
        self.repo_id = str(self.source.get("repo_id", "") or "")
        self.discovery = dict(self.source.get("discovery") or {})
        self.download = dict(self.source.get("download") or {})
        branch = self.source.get("revision") or self.discovery.get("revision") or self.discovery.get("branch")
        self.branch = str(branch or "master")
        self.api_base = str(
            self.source.get("api_base")
            or self.source.get("endpoint")
            or self.source.get("base_url")
            or "https://modelscope.cn"
        ).rstrip("/")
        mirror = self.source.get("mirror_dir")
        if not mirror:
            acq = self.source.get("acquire")
            if isinstance(acq, Mapping):
                mirror = acq.get("mirror_dir")
        self.mirror_dir = Path(os.path.expandvars(str(mirror))).expanduser() if mirror else None
        self._lock = __import__("threading").Lock()
        self._known_batches: Dict[str, Dict[str, Any]] = {}
        self._remote_meta_cache: Dict[str, Dict[str, Any]] = {}
        self._remote_revision: Optional[str] = None
        self._dataset_id: Optional[str] = None
        raw_include = self.source.get("include_datasets")
        if raw_include is None:
            raw_include = self.discovery.get("include_datasets")
        if isinstance(raw_include, str):
            raw_include = [raw_include]
        self.include_datasets = {
            str(ds).strip().lower()
            for ds in (raw_include or [])
            if str(ds).strip() and str(ds).strip() != "*"
        }
        self._timeout = float(self.download.get("timeout", 60.0))
        self._retries = max(0, int(self.download.get("retries", 3)))
        self._resume = bool(self.download.get("resume", True))
        self.workers = int(self.download.get("workers", 1))
        if self.workers < 1:
            raise ValueError(f"download.workers must be >= 1, got {self.workers}")
        self._max_redirects = int(self.download.get("max_redirects", 10))
        if self._max_redirects < 1:
            raise ValueError(f"download.max_redirects must be >= 1, got {self._max_redirects}")
        self._allow_insecure_redirect = bool(self.download.get("allow_insecure_redirect", False))
        self._backoff_base = max(0.0, float(self.download.get("backoff_base_seconds", 1.0)))
        self._backoff_max = max(0.0, float(self.download.get("backoff_max_seconds", 30.0)))
        self._token = resolve_modelscope_token(self.source)
        auth_cfg = self.source.get("auth") if isinstance(self.source.get("auth"), Mapping) else {}
        raw_trusted = self.source.get("trusted_domains") or auth_cfg.get("trusted_domains")
        if isinstance(raw_trusted, str):
            raw_trusted = [raw_trusted]
        self._trusted_domains = tuple(
            str(d).strip() for d in (raw_trusted or _DEFAULT_TRUSTED_DOMAINS) if str(d).strip()
        )
        self._opener = urllib.request.build_opener(
            SafeRedirectHandler(
                max_redirects=self._max_redirects,
                allow_insecure_redirect=self._allow_insecure_redirect,
            )
        )
        self._lookup_branch = self.branch
        # Optional byte-progress hook installed by GrowingProducer for liveness.
        self.on_progress: Optional[Callable[[int], None]] = None

    def _build_request(
        self,
        url: str,
        extra_headers: Optional[Mapping[str, str]] = None,
        *,
        accept_json: bool = False,
    ) -> urllib.request.Request:
        """Build a Request with optional ModelScope Bearer auth on trusted https hosts.

        Token is only attached to ``https://`` URLs on ``trusted_domains``
        (default ``modelscope.cn`` and subdomains, dot-boundary matched); custom
        ``api_base`` hosts must be explicitly listed in ``trusted_domains``.
        """
        parsed = urllib.parse.urlsplit(str(url))
        if parsed.scheme.lower() not in ("http", "https"):
            raise RedirectSecurityError(f"disallowed URL scheme: {url!r}")
        headers: Dict[str, str] = {
            "User-Agent": "neobert-eeg-catalog/1",
            "Accept-Encoding": "identity",
        }
        if accept_json:
            headers["Accept"] = "application/json"
        if extra_headers:
            headers.update(dict(extra_headers))
        if self._token and parsed.scheme.lower() == "https" and _is_trusted_auth_host(
            parsed.hostname, self._trusted_domains
        ):
            if not any(k.lower() == "authorization" for k in headers):
                headers["Authorization"] = f"Bearer {self._token}"
        return urllib.request.Request(url, headers=headers)

    def _open_url(self, req: urllib.request.Request) -> Any:
        # Preserve direct urllib.request.urlopen monkeypatch seams in offline
        # tests/embedders; real traffic goes through our hardened opener.
        if urllib.request.urlopen is not _ORIGINAL_URLOPEN:
            return urllib.request.urlopen(req, timeout=self._timeout)
        return self._opener.open(req, timeout=self._timeout)

    def _notify_progress(self, nbytes: int) -> None:
        cb = self.on_progress
        if cb is not None and nbytes > 0:
            try:
                cb(int(nbytes))
            except Exception:
                pass

    def _sleep_backoff(self, attempt: int, http_error: Optional[BaseException] = None) -> None:
        delay = min(self._backoff_max, self._backoff_base * (2 ** min(int(attempt), 8)))
        if http_error is not None:
            retry_after = _retry_after_seconds(http_error)
            if retry_after is not None:
                delay = max(delay, min(120.0, retry_after))
        if delay > 0:
            time.sleep(delay)

    @staticmethod
    def _read_response(response: Any) -> bytes:
        buf = bytearray()
        while True:
            chunk = response.read(_CHUNK)
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    def _read_response_with_progress(self, response: Any) -> bytes:
        buf = bytearray()
        while True:
            chunk = response.read(_CHUNK)
            if not chunk:
                break
            buf.extend(chunk)
            self._notify_progress(len(chunk))
        return bytes(buf)

    @property
    def dataset(self) -> str:
        return self.repo_id.split("/")[-1] if self.repo_id else ""

    @property
    def local(self) -> bool:
        return self.mirror_dir is not None

    # ------------------------------------------------------------------
    # discovery

    def poll(self) -> Dict[str, Any]:
        if self.local:
            return self._poll_local()
        return self._poll_remote()

    def _local_roots(self) -> List[Tuple[str, Path, Path]]:
        """Return ``(dataset, relative_root, absolute_root)`` sorted."""
        mirror = self.mirror_dir
        if mirror is None:
            return []
        corpus = mirror / "corpus"
        if not corpus.is_dir():
            return []
        roots: List[Tuple[str, Path, Path]] = []
        for ds_dir in sorted((p for p in corpus.iterdir() if p.is_dir()), key=lambda p: p.name):
            if self.include_datasets and ds_dir.name.lower() not in self.include_datasets:
                continue
            if (ds_dir / "build_meta.json").is_file():
                roots.append((ds_dir.name, ds_dir.relative_to(mirror), ds_dir))
            else:
                for child in sorted((p for p in ds_dir.iterdir() if p.is_dir()), key=lambda p: p.name):
                    if (child / "build_meta.json").is_file():
                        roots.append((ds_dir.name, child.relative_to(mirror), child))
        roots.sort(key=lambda item: (item[0].lower(), item[1].as_posix()))
        return roots

    def _sealed_info(self) -> Tuple[bool, Optional[str], Optional[str], Optional[List[Dict[str, Any]]]]:
        if self.mirror_dir is None:
            return False, None, None, None
        path = self.mirror_dir / "catalog" / "SEALED.json"
        if not path.is_file():
            return False, None, None, None
        try:
            payload = _read_json_file(path)
        except Exception:
            return False, None, None, None
        if not isinstance(payload, Mapping) or payload.get("sealed") is False:
            return False, None, None, None
        seq = payload.get("sequence")
        rev = payload.get("revision")
        descs = payload.get("descriptors") or payload.get("batches")
        return (
            True,
            str(seq) if seq is not None else None,
            str(rev) if rev is not None else None,
            list(descs) if isinstance(descs, list) else None,
        )

    def _local_revision(self) -> Optional[str]:
        if self.mirror_dir is None:
            return None
        for name in (
            "catalog/REVISION", "catalog/revision", "catalog/COMMIT",
            "catalog/COMMIT_SHA", "REVISION", ".revision",
        ):
            path = self.mirror_dir / name
            if path.is_file():
                value = path.read_text(encoding="utf-8").strip()
                if value:
                    return value
        return None

    def _local_uncommitted_roots(self) -> List[Tuple[str, Path, Path]]:
        """Local dataset roots that have files on disk but no build_meta.json.

        Under manifest-last publication ``build_meta.json`` is written/renamed
        last; directories containing shards/manifests/reports but no committed
        manifest are in-flight uploads and must be reported as pending.
        """
        mirror = self.mirror_dir
        if mirror is None:
            return []
        corpus = mirror / "corpus"
        if not corpus.is_dir():
            return []
        out: List[Tuple[str, Path, Path]] = []
        for ds_dir in sorted((p for p in corpus.iterdir() if p.is_dir()), key=lambda p: p.name):
            if ds_dir.name.startswith("."):
                continue
            if self.include_datasets and ds_dir.name.lower() not in self.include_datasets:
                continue
            if (ds_dir / "build_meta.json").is_file():
                continue
            direct_files = [
                p for p in ds_dir.iterdir() if p.is_file() and not p.name.startswith(".")
            ]
            known_subdirs = [
                d for d in ds_dir.iterdir()
                if d.is_dir() and not d.name.startswith(".") and d.name not in ("shards", "manifests")
            ]
            has_payload_subdir = any(
                (ds_dir / name).is_dir() for name in ("shards", "manifests")
            )
            if direct_files or has_payload_subdir or not known_subdirs:
                if any(p.is_file() for p in ds_dir.rglob("*")):
                    out.append((ds_dir.name, ds_dir.relative_to(mirror), ds_dir))
                    continue
            for child in sorted(known_subdirs, key=lambda p: p.name):
                if (child / "build_meta.json").is_file():
                    continue
                if any(p.is_file() for p in child.rglob("*")):
                    out.append((ds_dir.name, child.relative_to(mirror), child))
        return out

    def _poll_local(self) -> Dict[str, Any]:
        mirror = self.mirror_dir
        pending: List[Dict[str, Any]] = []
        raw_batches: List[Dict[str, Any]] = []
        meta_hashes: List[str] = []
        if mirror is not None:
            for dataset, rel_root, abs_root in self._local_uncommitted_roots():
                pending.append({
                    "dataset": dataset,
                    "root": rel_root.as_posix(),
                    "status": "pending",
                    "retryable": True,
                    "reason": "build_meta.json not published yet (manifest-last upload in progress)",
                })
            found_local_datasets = set()
            for dataset, rel_root, abs_root in self._local_roots():
                found_local_datasets.add(str(dataset).lower())
                ok, status, reason = _check_local_report(abs_root)
                if not ok:
                    pending.append({
                        "dataset": dataset, "root": rel_root.as_posix(),
                        "status": status, "reason": reason,
                    })
                    continue
                try:
                    loaded = self._load_local_metadata(abs_root)
                    descriptors = self._descriptors_from_metadata(
                        dataset=dataset, root=rel_root.as_posix(),
                        meta=loaded["meta"], index=loaded["index"],
                        revision="pending",
                        computed_meta_sha=_sha256_file(abs_root / "build_meta.json"),
                        meta_size=(abs_root / "build_meta.json").stat().st_size,
                        sizes=self._local_global_sizes(abs_root, loaded["meta"]),
                        base_batch_id=self._base_batch_id(dataset, rel_root, loaded["meta"]),
                    )
                    meta_hashes.append(descriptors[0]["meta_sha256"])
                    raw_batches.extend(descriptors)
                except (CatalogError, ValueError, KeyError, TypeError, FileNotFoundError) as exc:
                    pending.append({
                        "dataset": dataset, "root": rel_root.as_posix(),
                        "status": "invalid",
                        "reason": f"{type(exc).__name__}: {exc}",
                    })
            covered_local_ds = {
                str(p.get("dataset", "")).lower() for p in pending
            } | found_local_datasets
            for missing_ds in sorted(self.include_datasets - covered_local_ds):
                pending.append({
                    "dataset": missing_ds, "root": f"corpus/{missing_ds}",
                    "status": "pending", "retryable": True,
                    "reason": "dataset root not published yet (no build_meta.json)",
                })
        sealed, sealed_seq, sealed_rev, sealed_descs = self._sealed_info()
        marker_rev = self._local_revision()
        if sealed_rev:
            revision = sealed_rev
        elif marker_rev:
            revision = marker_rev
        else:
            revision = _sha256_bytes(
                json.dumps(sorted(meta_hashes)).encode("utf-8")
            ) if meta_hashes else ""
        raw_batches.sort(key=self._descriptor_sort_key)
        sequence = sealed_seq or self._sequence_for(raw_batches)
        for desc in raw_batches:
            desc["revision"] = revision
            desc["sequence"] = sequence
            desc["catalog_sequence"] = sequence
            self._remember_batch(desc)
        return {
            "revision": revision,
            "sequence": sequence,
            "sealed": bool(sealed),
            "pending": pending,
            "batches": raw_batches,
        }

    @staticmethod
    def _descriptor_sort_key(desc: Mapping[str, Any]) -> Tuple[str, str, str, str]:
        return (
            str(desc.get("dataset", "")).lower(),
            str(desc.get("root", "")),
            str(desc.get("split", "")),
            str(desc.get("batch_id", "")),
        )

    @staticmethod
    def _base_batch_id(dataset: str, rel_root: Path, meta: Mapping[str, Any]) -> str:
        if meta.get("batch_id"):
            return str(meta["batch_id"])
        parts = rel_root.parts
        if len(parts) > 2 and parts[-1] != dataset:
            return str(parts[-1])
        return str(dataset)

    @staticmethod
    def _sequence_for(descriptors: Iterable[Mapping[str, Any]]) -> str:
        identities = sorted(
            [
                str(d.get("dataset", "")),
                str(d.get("batch_id", "")),
                str(d.get("split", "")),
                str(d.get("meta_sha256", "")),
            ]
            for d in descriptors
        )
        return hashlib.sha256(
            json.dumps(identities, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]

    def _local_global_sizes(self, root: Path, meta: Mapping[str, Any]) -> Dict[str, int]:
        sizes: Dict[str, int] = {}
        for key in ("shard_index_file", "recordings_file", "splits_file"):
            name = meta.get(key)
            if name and (root / str(name)).is_file():
                sizes[str(name)] = (root / str(name)).stat().st_size
        return sizes

    def _descriptors_from_metadata(
        self,
        *,
        dataset: str,
        root: str,
        meta: Mapping[str, Any],
        index: Sequence[Mapping[str, Any]],
        revision: str,
        computed_meta_sha: str,
        meta_size: int,
        sizes: Mapping[str, int],
        base_batch_id: str,
    ) -> List[Dict[str, Any]]:
        by_split: Dict[str, List[Mapping[str, Any]]] = {}
        for row in index:
            split_id = int(row.get("split", 0))
            if split_id == 0:
                by_split.setdefault("train", []).append(row)
            elif split_id == 1:
                by_split.setdefault("val", []).append(row)
        if not by_split:
            raise CatalogError("shard index has no train or val rows")
        files: Dict[str, Dict[str, Any]] = {
            "build_meta.json": {"size": int(meta_size), "sha256": computed_meta_sha}
        }
        for key, sha_key in (
            ("shard_index_file", "shard_index_sha256"),
            ("recordings_file", "recordings_sha256"),
            ("splits_file", "splits_sha256"),
        ):
            name = meta.get(key)
            if name:
                entry: Dict[str, Any] = {}
                if name in sizes:
                    entry["size"] = int(sizes[name])
                if meta.get(sha_key):
                    entry["sha256"] = str(meta[sha_key]).lower()
                if entry:
                    files[str(name)] = entry
        descriptors: List[Dict[str, Any]] = []
        for split in sorted(by_split, key=lambda s: 0 if s == "train" else 1):
            rows = by_split[split]
            desc: Dict[str, Any] = {
                "dataset": dataset,
                "batch_id": base_batch_id,
                "revision": revision,
                "root": root,
                "meta_sha256": computed_meta_sha,
                "meta_size": int(meta_size),
                "split": split,
                "shard_index_size": int(sizes.get(str(meta.get("shard_index_file")), 0)),
                "recordings_size": int(sizes.get(str(meta.get("recordings_file")), 0)),
                "splits_size": int(sizes.get(str(meta.get("splits_file")), 0)),
                "files": dict(files),
                "shard_count": len(rows),
                "window_count": sum(int(r.get("n_rows", 0) or 0) for r in rows),
                "total_bytes": sum(
                    int(r.get("size_bytes", 0) or 0) + int(r.get("manifest_size", 0) or 0)
                    for r in rows
                ),
                "generation": meta.get("generation"),
            }
            descriptors.append(desc)
        return descriptors

    def _remember_batch(self, desc: Mapping[str, Any]) -> None:
        batch = dict(desc)
        self._known_batches[str(batch.get("batch_id", ""))] = batch
        self._known_batches[
            f"{str(batch.get('dataset', '')).lower()}:{batch.get('batch_id', '')}:{batch.get('split', '')}"
        ] = batch

    # ------------------------------------------------------------------
    # local metadata / validation

    def _load_local_metadata(self, root: Path) -> Dict[str, Any]:
        meta_path = root / "build_meta.json"
        if not meta_path.is_file():
            raise CatalogError(f"missing build_meta.json in {root}")
        meta = _read_json_file(meta_path)
        if not isinstance(meta, Mapping):
            raise CatalogError("build_meta.json is not an object")
        fmt = _fmt_for(str(meta.get("shard_index_file", "")), meta)
        loaded: Dict[str, Any] = {"meta": dict(meta)}
        for key, file_key, sha_key in (
            ("splits", "splits_file", "splits_sha256"),
            ("index", "shard_index_file", "shard_index_sha256"),
            ("recordings", "recordings_file", "recordings_sha256"),
        ):
            name = meta.get(file_key)
            if not name:
                raise CatalogError(f"build_meta missing {file_key}")
            rel = _safe_rel(str(name))
            path = root / rel
            if not path.is_file() or path.stat().st_size <= 0:
                raise CatalogError(f"missing or empty global file {rel}")
            expected = meta.get(sha_key)
            if expected and _sha256_file(path).lower() != str(expected).lower():
                raise CatalogError(f"metadata sha256 mismatch for {rel}")
            if key == "splits":
                payload = _read_json_file(path)
                if not isinstance(payload, Mapping):
                    raise CatalogError("splits file is not an object")
                loaded["splits"] = payload
            elif key == "index":
                rows = _read_table_path(path, _fmt_for(rel, meta))
                if not isinstance(rows, list):
                    raise CatalogError("shard index is not a row table")
                loaded["index"] = rows
            else:
                rows = _read_table_path(path, _fmt_for(rel, meta))
                if not isinstance(rows, list):
                    raise CatalogError("recordings table is not a row table")
                loaded["recordings"] = rows
        index = loaded.get("index") or []
        if not index:
            raise CatalogError("shard index is empty")
        for row in index:
            shard_rel = _safe_rel(str(row.get("shard_relpath") or ""))
            manifest_rel = _safe_rel(str(row.get("manifest_relpath") or ""))
            expected_shard = row.get("size_bytes")
            expected_manifest = row.get("manifest_size")
            if expected_shard is None or expected_manifest is None:
                raise CatalogError(f"index row {shard_rel} lacks sizes")
            err = _file_exists_nonempty(root / shard_rel, int(expected_shard))
            if err:
                raise CatalogError(f"shard invalid: {err}")
            err = _file_exists_nonempty(root / manifest_rel, int(expected_manifest))
            if err:
                raise CatalogError(f"manifest invalid: {err}")
        return loaded

    # ------------------------------------------------------------------
    # metadata(batch)

    def _resolve_batch(self, batch: Any) -> Dict[str, Any]:
        if isinstance(batch, Mapping):
            return dict(batch)
        key = str(batch)
        if key in self._known_batches:
            return dict(self._known_batches[key])
        for candidate in self._known_batches.values():
            if str(candidate.get("batch_id")) == key:
                return dict(candidate)
        raise CatalogError(f"unknown batch descriptor: {batch!r}")

    def metadata(self, batch: Any) -> Dict[str, Any]:
        desc = self._resolve_batch(batch)
        if self.local and self.mirror_dir is not None:
            root_rel = _safe_rel(str(desc.get("root") or f"corpus/{desc.get('dataset')}"))
            root = self.mirror_dir / root_rel
            loaded = self._load_local_metadata(root)
            meta = loaded["meta"]
            meta_path = root / "build_meta.json"
            expected_meta = desc.get("meta_sha256")
            if expected_meta and _sha256_file(meta_path).lower() != str(expected_meta).lower():
                raise CatalogError("build_meta.json sha256 differs from descriptor")
            return {
                "meta": dict(meta),
                "splits": dict(loaded["splits"]),
                "index": [dict(r) for r in loaded["index"]],
                "recordings": [dict(r) for r in loaded["recordings"]],
            }
        return self._remote_metadata(desc)

    # ------------------------------------------------------------------
    # ModelScope remote API

    @staticmethod
    def _validate_envelope(payload: Any, url: str) -> None:
        """Reject ModelScope HTTP-200 business errors (``Code`` / ``Success``)."""
        if not isinstance(payload, Mapping):
            return
        code_raw = payload.get("Code", payload.get("code"))
        success = payload.get("Success", payload.get("success"))
        code_int: Optional[int] = None
        if code_raw is not None:
            try:
                code_int = int(code_raw)
            except (TypeError, ValueError):
                raise RetryableCatalogError(
                    f"GET {url} returned non-integer Code={code_raw!r}"
                ) from None
        failed = (code_int is not None and code_int not in (0, 200)) or (success is False)
        if not failed:
            return
        message = str(payload.get("Message") or payload.get("message") or "")
        msg_l = message.lower()
        retryable = (
            (code_int is not None and (code_int in (408, 425, 429) or 500 <= code_int < 600))
            or code_int is None
            or any(k in msg_l for k in ("rate limit", "too many", "throttl", "qps", "timeout", "temporar"))
        )
        text = (
            f"GET {url} business failure: Code={code_raw!r} Success={success!r} "
            f"Message={message[:200]!r}"
        )
        if code_int in (401, 403):
            raise CatalogAccessError(f"{text} (check ModelScope authentication/permission)")
        if retryable:
            raise RetryableCatalogError(text)
        raise CatalogError(text)

    def _http_get_json(self, url: str) -> Any:
        last: Optional[Exception] = None
        last_retryable = True
        attempts = self._retries + 1
        for attempt in range(attempts):
            try:
                req = self._build_request(url, accept_json=True)
                with self._open_url(req) as response:
                    raw = self._read_response(response)
                payload = json.loads(raw.decode("utf-8"))
                self._validate_envelope(payload, url)
                return payload
            except RedirectSecurityError:
                raise
            except urllib.error.HTTPError as exc:
                code = int(getattr(exc, "code", 0) or 0)
                last = exc
                if code == 404:
                    raise RemoteNotFoundError(f"GET {url} failed: HTTP 404") from exc
                if code in (401, 403):
                    raise CatalogAccessError(
                        f"GET {url} failed: HTTP {code} (ModelScope authentication/permission failed)"
                    ) from exc
                if code in (408, 425, 429) or code >= 500:
                    last_retryable = True
                    if attempt + 1 < attempts:
                        self._sleep_backoff(attempt, exc)
                        continue
                    break
                raise CatalogAccessError(f"GET {url} failed: HTTP {code}: {exc.reason}") from exc
            except RetryableCatalogError as exc:
                last = exc
                last_retryable = True
            except CatalogError:
                raise
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                # Gateways/proxies can serve HTML error bodies with HTTP 200.
                last = exc
                last_retryable = True
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
                last = exc
                last_retryable = True
            if attempt + 1 < attempts:
                self._sleep_backoff(attempt)
        cls = RetryableCatalogError if last_retryable else CatalogError
        raise cls(f"GET {url} failed after {attempts} attempts: {type(last).__name__}: {last}") from last

    @staticmethod
    def _data_payload(payload: Any) -> Any:
        if isinstance(payload, Mapping):
            if "Data" in payload:
                return payload["Data"]
            if "data" in payload:
                return payload["data"]
        return payload

    @staticmethod
    def _extract_revision(payload: Any) -> Optional[str]:
        if not isinstance(payload, Mapping):
            return None
        holders = (payload, payload.get("Data"), payload.get("data"))
        candidates: List[str] = []
        for holder in holders:
            if not isinstance(holder, Mapping):
                continue
            for key in (
                "Revision", "revision", "CommitId", "commit_id",
                "LatestRevision", "latest_revision",
            ):
                value = holder.get(key)
                if isinstance(value, str) and value.strip():
                    candidates.append(value.strip())
            # Data.LatestCommitter may be an object {ShortId, Id, CommitId, ...}.
            for key in (
                "LatestCommitter", "latest_committer", "LatestCommit", "latest_commit",
            ):
                value = holder.get(key)
                if isinstance(value, str) and value.strip():
                    candidates.append(value.strip())
                if isinstance(value, Mapping):
                    for subkey in ("Id", "id", "CommitId", "commit_id", "ShortId", "short_id"):
                        sub = value.get(subkey)
                        if isinstance(sub, str) and sub.strip():
                            candidates.append(sub.strip())
        if not candidates:
            return None
        for candidate in candidates:
            text = str(candidate)
            if len(text) in (40, 64) and all(c in "0123456789abcdefABCDEF" for c in text):
                return text
        return candidates[0]

    @staticmethod
    def _entry_revision(entry: Mapping[str, Any]) -> Optional[str]:
        for key in ("Revision", "revision", "CommitId", "commit_id"):
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    @staticmethod
    def _looks_immutable_revision(value: Any) -> bool:
        # ModelScope returns a short commit SHA (7-12 hex chars) in
        # Data.LatestCommitter.ShortId; full 40/64-hex SHAs also work.  A
        # short commit id is immutable and safer than pinning the mutable
        # branch name.
        text = str(value or "").strip()
        return len(text) >= 7 and len(text) <= 64 and all(c in "0123456789abcdefABCDEF" for c in text)

    def _tree_page_revision(self, revision: Optional[str], page: int) -> str:
        if page == 1:
            return self._initial_tree_revision(revision)
        return str(revision or self.branch)

    def _initial_tree_revision(self, revision: Optional[str]) -> str:
        """Revision used for the first tree page.

        Full commit SHAs are immutable and used as-is.  A short committer
        hint or the configured branch is only a lookup handle for page 1; the
        repository commit returned there becomes the pinned revision for all
        subsequent pages and resolve URLs.
        """
        if revision and self._looks_immutable_revision(revision):
            return str(revision)
        return str(getattr(self, "_lookup_branch", self.branch))

    def _dataset_info(self) -> Dict[str, Any]:
        if not self.repo_id:
            raise CatalogError("source.repo_id is required for remote discovery")
        url = f"{self.api_base}/api/v1/datasets/{urllib.parse.quote(self.repo_id, safe='/')}"
        payload = self._http_get_json(url)
        data = self._data_payload(payload)
        if isinstance(data, Mapping):
            for key in ("Id", "id", "DatasetId", "dataset_id"):
                value = data.get(key)
                if value is not None:
                    self._dataset_id = str(value)
                    break
        if self._dataset_id is None:
            raise CatalogError("dataset info response lacks Data.Id")
        return data if isinstance(data, Mapping) else {}

    def _remote_tree(self) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        info = self._dataset_info()
        explicit = self.source.get("revision") or self.discovery.get("revision")
        explicit_str = str(explicit) if explicit else None
        # Only an immutable commit SHA may be used directly as a resolve ref.
        # Branch names ("master", etc.) are lookup handles for page 1 only and
        # must be pinned to the commit reported by the tree response.
        pin_explicit = (
            explicit_str if (explicit_str and self._looks_immutable_revision(explicit_str)) else None
        )
        branch_handle = explicit_str if (explicit_str and not pin_explicit) else str(self.branch)
        self._lookup_branch = branch_handle
        info_rev = self._extract_revision({"Data": info})
        if pin_explicit:
            revision: Optional[str] = str(pin_explicit)
        elif explicit_str:
            revision = None  # explicit branch/tag handle resolved via tree committer
        else:
            revision = (
                str(info_rev)
                if (info_rev and self._looks_immutable_revision(info_rev))
                else None
            )
        # Large pages collapse the recursive corpus tree (tens of thousands of
        # shard entries) into a handful of round-trips. The API accepts at least
        # 2000; at the default 100 the listing alone needed ~136 sequential
        # requests per poll, which dominates a slow/flaky connection.
        page_size = int(self.discovery.get("tree_page_size") or 2000)
        roots = (
            [f"corpus/{ds}" for ds in sorted(self.include_datasets)]
            if self.include_datasets
            else ["corpus"]
        )
        entries: List[Dict[str, Any]] = []
        seen_entries = set()
        for root in roots:
            page = 1
            seen_paths = set()
            while page <= 1000:
                params = urllib.parse.urlencode({
                    "Revision": self._tree_page_revision(revision, page),
                    "Root": root,
                    "Recursive": "true",
                    "PageNumber": str(page),
                    "PageSize": str(page_size),
                })
                url = (
                    f"{self.api_base}/api/v1/datasets/"
                    f"{urllib.parse.quote(str(self._dataset_id), safe='')}/repo/tree?{params}"
                )
                payload = self._http_get_json(url)
                response_rev = self._extract_revision(payload) or self._extract_revision(
                    {"Data": self._data_payload(payload)}
                )
                data = self._data_payload(payload)
                if data is None:
                    raise RetryableCatalogError(
                        f"GET {url} returned Data=null instead of a tree listing"
                    )
                files: List[Any] = []
                total: Optional[int] = None
                found_files = False
                if isinstance(data, list):
                    files = data
                    found_files = True
                elif isinstance(data, Mapping):
                    for key in ("Files", "files", "Items", "items", "FileList", "file_list"):
                        value = data.get(key)
                        if isinstance(value, list):
                            files = value
                            found_files = True
                            break
                    for key in ("Total", "total", "TotalCount", "total_count"):
                        if data.get(key) is not None:
                            try:
                                total = int(data[key])
                            except (TypeError, ValueError):
                                total = None
                            break
                    if total is None:
                        for key in ("Total", "total", "TotalCount", "total_count"):
                            if isinstance(payload, Mapping) and payload.get(key) is not None:
                                try:
                                    total = int(payload[key])
                                except (TypeError, ValueError):
                                    total = None
                                break
                if not found_files and total != 0:
                    raise RetryableCatalogError(
                        f"GET {url} tree response has no Files list "
                        f"(keys={sorted(str(k) for k in data)[:8] if isinstance(data, Mapping) else type(data).__name__})"
                    )
                # Pin the repository-level commit (LatestCommitter), not a file's
                # Revision (commit when that file last changed) and not SEALED.json's
                # revision (content hash from seal_mirror, not a git commit).
                if pin_explicit:
                    revision = str(pin_explicit)
                elif revision is None:
                    if response_rev and str(response_rev) != branch_handle:
                        revision = str(response_rev)
                elif response_rev and str(response_rev) != str(revision):
                    if page == 1 and not entries and not pin_explicit:
                        revision = str(response_rev)
                    elif str(response_rev).startswith(str(revision)) or str(revision).startswith(str(response_rev)):
                        if len(str(response_rev)) > len(str(revision)):
                            revision = str(response_rev)
                    else:
                        raise CatalogError(
                            "repository HEAD moved during tree listing: "
                            f"pinned revision {revision} vs observed {response_rev}"
                        )
                if not files:
                    break
                new_page_paths = 0
                for entry in files:
                    if not isinstance(entry, Mapping):
                        continue
                    path = _entry_path(entry)
                    if not path:
                        continue
                    if path in seen_paths:
                        continue
                    seen_paths.add(path)
                    new_page_paths += 1
                    if _is_dir_entry(entry):
                        continue
                    if path in seen_entries:
                        continue
                    seen_entries.add(path)
                    entries.append(entry)
                if len(files) < page_size and (
                    total is None or len(seen_paths) >= total
                ):
                    break
                if total is not None and len(seen_paths) >= total:
                    break
                if new_page_paths == 0:
                    break
                page += 1
        revision = self._pinned_revision_candidate(revision) if (revision or pin_explicit) else ""
        if not revision or str(revision) == str(branch_handle):
            raise CatalogError(
                f"could not pin an immutable revision for {self.repo_id} "
                f"from ModelScope tree metadata (branch {branch_handle!r})"
            )
        return entries, revision

    def _pinned_revision_candidate(self, revision: Optional[str]) -> str:
        return str(revision or self.branch)

    def _remote_groups(self, entries: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Mapping[str, Any]]]:
        groups: Dict[str, Dict[str, Mapping[str, Any]]] = {}
        for entry in entries:
            path = _entry_path(entry)
            if not path:
                continue
            if path.endswith("/build_meta.json"):
                root = path[: -len("/build_meta.json")]
            else:
                continue
            root_entries: Dict[str, Mapping[str, Any]] = {}
            prefix = root.rstrip("/") + "/"
            for item in entries:
                ipath = _entry_path(item)
                if ipath and ipath.startswith(prefix):
                    root_entries[ipath[len(prefix):]] = item
            groups[root] = root_entries
        return groups

    def _remote_url(self, revision: str, path: str) -> str:
        return (
            f"{self.api_base}/datasets/"
            f"{urllib.parse.quote(self.repo_id, safe='/')}/resolve/"
            f"{urllib.parse.quote(str(revision), safe='')}/"
            f"{urllib.parse.quote(_safe_rel(path), safe='/')}"
        )

    def _remote_download_bytes(
        self,
        url: str,
        expected_size: Optional[int],
        expected_sha: Optional[str],
        *,
        raise_on_404: bool = False,
    ) -> bytes:
        last: Optional[Exception] = None
        last_retryable = True
        attempts = self._retries + 1
        for attempt in range(attempts):
            try:
                req = self._build_request(url)
                with self._open_url(req) as response:
                    data = self._read_response_with_progress(response)
                if expected_size is not None and len(data) != int(expected_size):
                    raise CatalogError(
                        f"remote size mismatch for {url}: {len(data)} != {expected_size}"
                    )
                if expected_sha and _sha256_bytes(data).lower() != str(expected_sha).lower():
                    raise CatalogError(f"remote sha256 mismatch for {url}")
                return data
            except RedirectSecurityError:
                raise
            except urllib.error.HTTPError as exc:
                code = int(getattr(exc, "code", 0) or 0)
                if code == 404:
                    if not raise_on_404:
                        return b""
                    raise RemoteNotFoundError(f"remote GET {url} failed: HTTP 404") from exc
                last = exc
                last_retryable = code in (408, 425, 429) or code >= 500
                if not last_retryable:
                    raise CatalogAccessError(
                        f"remote GET {url} failed: HTTP {code} (check authentication/permission)"
                    ) from exc
                if attempt + 1 < attempts:
                    self._sleep_backoff(attempt, exc)
                    continue
                break
            except CatalogError as exc:
                # Never accept mismatched metadata. Re-fetch only within the retry budget.
                last = exc
                last_retryable = False
            except FileNotFoundError as exc:
                last = exc
                last_retryable = False
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
                last = exc
                last_retryable = True
            if attempt + 1 < attempts:
                self._sleep_backoff(attempt)
        if isinstance(last, CatalogError):
            raise last
        cls = RetryableCatalogError if last_retryable else CatalogError
        raise cls(f"remote GET {url} failed after {attempts} attempts: {last}") from last

    def _remote_revision_value(self, entries: Sequence[Mapping[str, Any]], tree_rev: Optional[str]) -> str:
        if tree_rev:
            return str(tree_rev)
        return self.branch

    def _poll_remote(self) -> Dict[str, Any]:
        entries, tree_rev = self._remote_tree()
        revision = self._remote_revision_value(entries, tree_rev)
        self._remote_revision = revision
        path_entries: Dict[str, Mapping[str, Any]] = {}
        for entry in entries:
            path = _entry_path(entry)
            if path:
                path_entries[path] = entry
        groups = self._remote_groups(entries)
        if self.include_datasets:
            # Bounded smoke/operational scope: only materialize metadata for
            # the explicitly requested datasets.
            groups = {
                root: files
                for root, files in groups.items()
                if len(root.split("/")) >= 2
                and root.split("/")[1].lower() in self.include_datasets
            }
        pending: List[Dict[str, Any]] = []
        descriptors: List[Dict[str, Any]] = []
        meta_hashes: List[str] = []

        # Optional remote seal marker.  The corpus listing is rooted at
        # `corpus`, so catalog/SEALED.json is fetched directly at the pinned
        # git commit.  A 404 at that immutable commit means not sealed; other
        # transport failures must surface as retryable poll errors rather than
        # being mistaken for an unsealed or empty corpus.
        sealed = False
        sealed_seq: Optional[str] = None
        sealed_rev: Optional[str] = None
        transport_revision = revision
        seal_candidates = [
            ("catalog/SEALED.json", path_entries.get("catalog/SEALED.json")),
            ("corpus/SEALED.json", path_entries.get("corpus/SEALED.json")),
        ]
        for seal_path, seal_entry in seal_candidates:
            try:
                data = self._remote_download_bytes(
                    self._remote_url(transport_revision, seal_path),
                    _entry_size(seal_entry) if seal_entry else None,
                    _entry_sha(seal_entry) if seal_entry else None,
                    raise_on_404=True,
                )
            except RemoteNotFoundError as exc:
                if seal_entry is not None:
                    raise RetryableCatalogError(
                        f"listed seal marker {seal_path} returned 404 at {transport_revision}"
                    ) from exc
                continue
            except (RetryableCatalogError, CatalogAccessError, RedirectSecurityError):
                raise
            except CatalogError as exc:
                if seal_entry is not None:
                    raise RetryableCatalogError(
                        f"cannot read listed seal marker {seal_path}: {exc}"
                    ) from exc
                continue
            try:
                payload = json.loads(data.decode("utf-8"))
            except Exception as exc:
                if seal_entry is not None:
                    raise RetryableCatalogError(f"invalid JSON in {seal_path}: {exc}") from exc
                continue
            if isinstance(payload, Mapping) and payload.get("sealed") is not False:
                sealed = True
                if payload.get("sequence") is not None:
                    sealed_seq = str(payload["sequence"])
                if payload.get("revision"):
                    sealed_rev = str(payload["revision"])
                break

        for root, files in sorted(groups.items(), key=lambda item: item[0]):
            parts = root.split("/")
            if len(parts) < 2 or parts[0] != "corpus":
                continue
            dataset = parts[1]
            root_entries = files
            report = root_entries.get("ingest_report.json")
            meta_entry = root_entries.get("build_meta.json")
            # Content-addressed metadata cache. ``build_meta.json`` embeds the
            # sha256 of every file it references (shard_index/recordings/splits),
            # so a hit on the tree-published sha256 of build_meta plus
            # ingest_report pins the entire per-dataset metadata closure. This
            # survives the floating corpus revision: unchanged batches are not
            # re-downloaded every poll even as upstream advances master.
            # Previously ~176 MB of metadata (recordings.parquet dominates)
            # was re-fetched every cycle, which starved shard admission as the
            # corpus grew.
            tree_meta_sha = _entry_sha(meta_entry) if meta_entry is not None else None
            tree_report_sha = _entry_sha(report) if report is not None else "-"
            cache_key = (
                f"{root}|meta|{tree_meta_sha}|{tree_report_sha}"
                if tree_meta_sha
                else None
            )
            cache_hit: Optional[Dict[str, Any]] = (
                self._remote_meta_cache.get(cache_key) if cache_key else None
            )
            try:
                if cache_hit is not None:
                    status = str(cache_hit.get("report_status") or "ok")
                    reason = str(cache_hit.get("report_reason") or "")
                elif report is not None:
                    try:
                        raw = self._remote_download_bytes(
                            self._remote_url(revision, f"{root}/ingest_report.json"),
                            _entry_size(report), _entry_sha(report),
                        )
                        report_payload = json.loads(raw.decode("utf-8"))
                        status, reason = _parse_report_status(report_payload)
                        if status != "ok" and _report_verified_consistent(report_payload):
                            # Partial ingest streams whose sealed shards verify
                            # exactly (record-level rejects never enter shards)
                            # are admissible: coverage is reduced, integrity is
                            # proven.  Matches the upstream accepted_partial
                            # practice, enforced mechanically here.
                            status, reason = "ok", ""
                    except (CatalogAccessError, RedirectSecurityError):
                        raise
                    except (CatalogError, ValueError, TypeError) as exc:
                        status, reason = (
                            ("retrying" if isinstance(exc, RetryableCatalogError) else "invalid"),
                            f"cannot read ingest_report: {exc}",
                        )
                else:
                    status, reason = "ok", ""
                if status != "ok":
                    pending.append({
                        "dataset": dataset, "root": root,
                        "status": status, "reason": reason,
                    })
                    continue
                if meta_entry is None:
                    raise CatalogError("missing build_meta.json entry")
                meta_path = f"{root}/build_meta.json"
                if cache_hit is not None:
                    meta = dict(cache_hit["meta"])
                    meta_sha = str(cache_hit["meta_sha"])
                    meta_raw_len = int(cache_hit["meta_size"])
                    sizes = dict(cache_hit["sizes"])
                    index = [dict(r) for r in cache_hit["index"]]
                    base_batch_id = str(cache_hit["base_batch_id"])
                else:
                    meta_raw = self._remote_download_bytes(
                        self._remote_url(revision, meta_path),
                        _entry_size(meta_entry), _entry_sha(meta_entry),
                    )
                    meta = json.loads(meta_raw.decode("utf-8"))
                    if not isinstance(meta, Mapping):
                        raise CatalogError("build_meta.json is not an object")
                    meta_sha = _sha256_bytes(meta_raw)
                    meta_raw_len = len(meta_raw)
                    globals_data: Dict[str, Any] = {}
                    sizes = {"build_meta.json": len(meta_raw)}
                    for key, file_key, sha_key, json_only in (
                        ("splits", "splits_file", "splits_sha256", True),
                        ("index", "shard_index_file", "shard_index_sha256", False),
                        ("recordings", "recordings_file", "recordings_sha256", False),
                    ):
                        name = meta.get(file_key)
                        if not name:
                            raise CatalogError(f"build_meta missing {file_key}")
                        rel = _safe_rel(str(name))
                        entry = root_entries.get(rel)
                        if entry is None:
                            raise IncompleteBatchError(f"missing global file entry {rel}")
                        raw = self._remote_download_bytes(
                            self._remote_url(revision, f"{root}/{rel}"),
                            _entry_size(entry),
                            meta.get(sha_key),
                        )
                        if not raw:
                            raise IncompleteBatchError(f"empty or 404 global file {rel}")
                        expected = meta.get(sha_key)
                        if expected and _sha256_bytes(raw).lower() != str(expected).lower():
                            raise CatalogError(f"metadata sha256 mismatch for {rel}")
                        sizes[rel] = len(raw)
                        if json_only:
                            payload = json.loads(raw.decode("utf-8"))
                            if not isinstance(payload, Mapping):
                                raise CatalogError("splits file is not an object")
                            globals_data["splits"] = payload
                        else:
                            globals_data[key] = _read_table_bytes(raw, _fmt_for(rel, meta), rel)
                    index = globals_data.get("index") or []
                    base_batch_id = str(meta.get("batch_id") or (
                        parts[-1] if len(parts) > 2 else dataset
                    ))
                if not index:
                    raise CatalogError("shard index is empty")
                for row in index:
                    shard_rel = _safe_rel(str(row.get("shard_relpath") or ""))
                    manifest_rel = _safe_rel(str(row.get("manifest_relpath") or ""))
                    expected_shard = int(row.get("size_bytes", 0) or 0)
                    expected_manifest = int(row.get("manifest_size", 0) or 0)
                    if expected_shard <= 0 or expected_manifest <= 0:
                        raise CatalogError("index row has zero/negative sizes")
                    for rel, expected in ((shard_rel, expected_shard), (manifest_rel, expected_manifest)):
                        entry = root_entries.get(rel)
                        if entry is None:
                            raise IncompleteBatchError(f"missing referenced file {rel}")
                        esize = _entry_size(entry)
                        if esize is not None and int(esize) != expected:
                            raise CatalogError(
                                f"size mismatch for {rel}: {esize} != {expected}"
                            )
                        if esize is not None and int(esize) <= 0:
                            raise CatalogError(f"empty referenced file {rel}")
                descs = self._descriptors_from_metadata(
                    dataset=dataset, root=root, meta=meta, index=index,
                    revision=revision, computed_meta_sha=meta_sha,
                    meta_size=meta_raw_len, sizes=sizes,
                    base_batch_id=base_batch_id,
                )
                meta_hashes.append(meta_sha)
                descriptors.extend(descs)
                if cache_hit is None:
                    cached_record = {
                        "meta": dict(meta),
                        "splits": dict(globals_data.get("splits") or {}),
                        "index": [dict(r) for r in (globals_data.get("index") or [])],
                        "recordings": [dict(r) for r in (globals_data.get("recordings") or [])],
                        "meta_sha": meta_sha,
                        "meta_size": meta_raw_len,
                        "sizes": dict(sizes),
                        "base_batch_id": base_batch_id,
                        "report_status": status,
                        "report_reason": reason,
                    }
                    self._remote_meta_cache[f"{root}|{revision}|{meta_sha}"] = cached_record
                    # Revision-free alias: meta_sha is content-addressed (the
                    # sha256 of build_meta.json, which the tree republishes as
                    # the blob Sha256), so revision pinning is redundant for
                    # correctness and harmful under a floating branch - the
                    # admission path would otherwise miss this cache whenever
                    # upstream advances master mid-poll.
                    if meta_sha:
                        self._remote_meta_cache[f"{root}|ameta|{meta_sha}"] = cached_record
                    if cache_key:
                        self._remote_meta_cache[cache_key] = cached_record
            except IncompleteBatchError as exc:
                pending.append({
                    "dataset": dataset, "root": root,
                    "status": "pending",
                    "retryable": True,
                    "reason": f"referenced files not yet committed at pinned revision: {exc}",
                })
            except (CatalogAccessError, RedirectSecurityError):
                raise
            except (CatalogError, TimeoutError, ConnectionError, ValueError, TypeError, KeyError) as exc:
                retryable = isinstance(
                    exc, (RetryableCatalogError, TimeoutError, ConnectionError)
                )
                pending.append({
                    "dataset": dataset, "root": root,
                    "status": "retrying" if retryable else "invalid",
                    "retryable": bool(retryable),
                    "reason": f"{type(exc).__name__}: {exc}",
                })
        # Requested datasets with no visible root at the pinned commit are
        # pending (possibly still uploading or transient tree lag), never a
        # reason to report an empty corpus as finished.
        found_datasets = {
            root.split("/")[1].lower()
            for root in groups
            if len(root.split("/")) >= 2 and root.split("/")[0] == "corpus"
        }
        for missing_ds in sorted(self.include_datasets - found_datasets):
            pending.append({
                "dataset": missing_ds, "root": f"corpus/{missing_ds}",
                "status": "missing", "retryable": True,
                "reason": "no corpus root found at pinned revision",
            })
        # Manifest-last: any files under corpus/<ds> that are not covered by a
        # visible build_meta.json root belong to an upload still in progress and
        # must be reported as pending (never silently invisible or finished).
        grouped_prefixes = sorted(groups.keys())
        uncommitted_ds: Dict[str, str] = {}
        for path in sorted(path_entries.keys()):
            parts = path.split("/")
            if len(parts) < 3 or parts[0] != "corpus" or parts[1].startswith("."):
                continue
            ds_lower = parts[1].lower()
            if self.include_datasets and ds_lower not in self.include_datasets:
                continue
            if any(path.startswith(gp.rstrip("/") + "/") for gp in grouped_prefixes):
                continue
            if any(seg.startswith(".") for seg in parts[2:]):
                continue
            ds_root = f"corpus/{parts[1]}"
            uncommitted_ds.setdefault(ds_lower, ds_root)
        pending_roots = {str(p.get("root")) for p in pending}
        for ds_lower in sorted(uncommitted_ds):
            root = uncommitted_ds[ds_lower]
            if any(
                r == root or r.startswith(root.rstrip("/") + "/")
                for r in pending_roots
            ):
                continue
            pending.append({
                "dataset": root.split("/")[1],
                "root": root,
                "status": "pending",
                "retryable": True,
                "reason": "files present without build_meta.json (manifest-last upload in progress)",
            })
        # Never overwrite transport git commit with SEALED.json.revision:
        # seal_mirror writes a content/meta hash there, which 404s on resolve.
        revision = transport_revision
        descriptors.sort(key=self._descriptor_sort_key)
        sequence = sealed_seq or self._sequence_for(descriptors)
        for desc in descriptors:
            desc["revision"] = revision
            desc["sequence"] = sequence
            desc["catalog_sequence"] = sequence
            self._remember_batch(desc)
        return {
            "revision": revision,
            "seal_revision": sealed_rev,
            "sequence": sequence,
            "sealed": bool(sealed),
            "pending": pending,
            "batches": descriptors,
        }

    def _remote_metadata(self, desc: Mapping[str, Any]) -> Dict[str, Any]:
        root = _safe_rel(str(desc.get("root") or f"corpus/{desc.get('dataset')}"))
        revision = str(desc.get("revision") or self._remote_revision or self.branch)
        meta_sha = str(desc.get("meta_sha256") or "")
        cache_key = f"{root}|{revision}|{meta_sha}"
        # Revision-free content key first: meta_sha is the sha256 of
        # build_meta.json itself, so it already pins this closure. Under the
        # floating corpus branch the revision advances on every upstream
        # publish, which used to invalidate this cache for every batch and
        # force full metadata re-downloads during admission.
        content_key = f"{root}|ameta|{meta_sha}" if meta_sha else None
        cached = self._remote_meta_cache.get(content_key) if content_key else None
        if cached is None:
            cached = self._remote_meta_cache.get(cache_key)
        if cached is not None:
            return json.loads(json.dumps(cached))
        with tempfile.TemporaryDirectory(dir=str(self._ensure_cache_dir())) as tmp:
            base = Path(tmp)
            meta_dest = base / "build_meta.json"
            self.fetch(desc, "build_meta.json", meta_dest, None, meta_sha or None)
            meta = _read_json_file(meta_dest)
            if not isinstance(meta, Mapping):
                raise CatalogError("build_meta.json is not an object")
            loaded: Dict[str, Any] = {"meta": dict(meta)}
            for key, file_key, sha_key, json_only in (
                ("splits", "splits_file", "splits_sha256", True),
                ("index", "shard_index_file", "shard_index_sha256", False),
                ("recordings", "recordings_file", "recordings_sha256", False),
            ):
                name = meta.get(file_key)
                if not name:
                    raise CatalogError(f"build_meta missing {file_key}")
                rel = _safe_rel(str(name))
                dest = base / rel
                self.fetch(desc, rel, dest, None, meta.get(sha_key))
                if json_only:
                    payload = _read_json_file(dest)
                    if not isinstance(payload, Mapping):
                        raise CatalogError("splits file is not an object")
                    loaded[key] = payload
                else:
                    loaded[key] = _read_table_path(dest, _fmt_for(rel, meta))
            result = {
                "meta": dict(loaded["meta"]),
                "splits": dict(loaded["splits"]),
                "index": [dict(r) for r in loaded["index"]],
                "recordings": [dict(r) for r in loaded["recordings"]],
            }
            self._remote_meta_cache[cache_key] = result
            if content_key:
                self._remote_meta_cache[content_key] = result
            return json.loads(json.dumps(result))

    def _ensure_cache_dir(self) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir

    # ------------------------------------------------------------------
    # fetch

    def fetch(
        self,
        batch: Any,
        relpath: str,
        dest: Path,
        size: Optional[int],
        sha256: Optional[str],
    ) -> Path:
        desc = self._resolve_batch(batch)
        dest = Path(dest)
        rel = _safe_rel(relpath)
        expected_size = None if size is None else int(size)
        expected_sha = str(sha256).strip().lower() if sha256 else None
        if dest.exists() and dest.is_file() and self._matches(dest, expected_size, expected_sha):
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self.local and self.mirror_dir is not None:
            src = self._local_source_path(desc, rel)
            return self._copy_local(src, dest, expected_size, expected_sha)
        return self._fetch_remote(desc, rel, dest, expected_size, expected_sha)

    @staticmethod
    def _matches(path: Path, expected_size: Optional[int], expected_sha: Optional[str]) -> bool:
        try:
            if expected_size is not None and path.stat().st_size != expected_size:
                return False
            if expected_sha is not None and _sha256_file(path).lower() != expected_sha:
                return False
            return True
        except OSError:
            return False

    def _local_source_path(self, desc: Mapping[str, Any], rel: str) -> Path:
        assert self.mirror_dir is not None
        root_rel = _safe_rel(str(desc.get("root") or f"corpus/{desc.get('dataset')}"))
        root = self.mirror_dir / root_rel
        if rel.startswith(root_rel.rstrip("/") + "/"):
            rel = rel[len(root_rel.rstrip("/")) + 1:]
        src = root / _safe_rel(rel)
        if not src.is_file():
            raise CatalogError(f"local source file missing: {src}")
        return src

    def _copy_local(
        self,
        src: Path,
        dest: Path,
        expected_size: Optional[int],
        expected_sha: Optional[str],
    ) -> Path:
        part = dest.with_name(dest.name + ".part")
        try:
            part.unlink(missing_ok=True)
            with src.open("rb") as inp, part.open("wb") as out:
                while True:
                    chunk = inp.read(_CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    self._notify_progress(len(chunk))
            if expected_size is not None and part.stat().st_size != expected_size:
                raise CatalogError(
                    f"size mismatch for {src.name}: {part.stat().st_size} != {expected_size}"
                )
            if expected_sha is not None and _sha256_file(part) != expected_sha:
                raise CatalogError(f"sha256 mismatch for {src.name}")
            if part.stat().st_size <= 0:
                raise CatalogError(f"empty source file {src.name}")
            os.replace(part, dest)
            return dest
        except Exception:
            part.unlink(missing_ok=True)
            raise

    def _fetch_remote(
        self,
        desc: Mapping[str, Any],
        rel: str,
        dest: Path,
        expected_size: Optional[int],
        expected_sha: Optional[str],
    ) -> Path:
        root = _safe_rel(str(desc.get("root") or f"corpus/{desc.get('dataset')}"))
        path = rel if rel.startswith(root.rstrip("/") + "/") else f"{root}/{rel}"
        revision = str(desc.get("revision") or self._remote_revision or self.branch)
        url = self._remote_url(revision, path)
        part = dest.with_name(dest.name + ".part")
        attempts = self._retries + 1
        last: Optional[Exception] = None
        last_retryable = True
        for attempt in range(attempts):
            try:
                if part.exists() and not self._resume:
                    part.unlink()
                existing = part.stat().st_size if part.exists() else 0
                headers = {"Accept-Encoding": "identity"}
                if existing > 0:
                    headers["Range"] = f"bytes={existing}-"
                req = self._build_request(url, headers)
                with self._open_url(req) as response:
                    status = getattr(response, "status", None) or response.getcode()
                    mode = "ab" if (existing > 0 and status == 206) else "wb"
                    with part.open(mode) as out:
                        while True:
                            chunk = response.read(_CHUNK)
                            if not chunk:
                                break
                            out.write(chunk)
                            self._notify_progress(len(chunk))
                actual_size = part.stat().st_size
                if expected_size is not None and actual_size != expected_size:
                    raise CatalogError(
                        f"size mismatch for {path}: {actual_size} != {expected_size}"
                    )
                if actual_size <= 0:
                    raise CatalogError(f"empty remote file {path}")
                if expected_sha is not None and _sha256_file(part).lower() != expected_sha:
                    raise CatalogError(f"sha256 mismatch for {path}")
                os.replace(part, dest)
                return dest
            except RedirectSecurityError:
                raise
            except urllib.error.HTTPError as exc:
                code = int(getattr(exc, "code", 0) or 0)
                last = exc
                last_retryable = code in (408, 425, 429) or code >= 500
                if code == 404:
                    raise RemoteNotFoundError(f"fetch {url} failed: HTTP 404") from exc
                if not last_retryable:
                    raise CatalogAccessError(
                        f"fetch {url} failed: HTTP {code} (check authentication/permission)"
                    ) from exc
                if attempt + 1 < attempts:
                    self._sleep_backoff(attempt, exc)
                continue
            except CatalogError as exc:
                last = exc
                last_retryable = False
                part.unlink(missing_ok=True)
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
                last = exc
                last_retryable = True
            if attempt + 1 < attempts:
                self._sleep_backoff(attempt)
        if isinstance(last, CatalogError):
            raise last
        cls = RetryableCatalogError if last_retryable else CatalogError
        raise cls(f"fetch {url} failed after {attempts} attempts: {last}") from last


# ---------------------------------------------------------------------------
# manifest-last upload protocol


def _matches_any_pattern(rel: str, patterns: Iterable[str]) -> bool:
    path = Path(rel)
    for pat in patterns:
        p = str(pat).strip()
        if not p:
            continue
        if fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(path.name, p) or path.match(p):
            return True
    return False


def plan_manifest_last_phases(
    root: Path,
    *,
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Validate a sealed dataset and plan manifest-last upload phases.

    Returns three ordered phases:
      1. ``payload``: shard payloads and per-shard manifests.
      2. ``metadata``: global shard index, recordings, splits and ``ingest_report.json``.
      3. ``manifest``: ``build_meta.json`` ONLY (the commit marker, uploaded last).

    Refuses partial/interrupted datasets, corrupt global SHA-256s, or missing/
    size-mismatched referenced shard files before any upload starts.
    """
    root = Path(root)
    if not root.is_dir():
        raise CatalogError(f"dataset root does not exist: {root}")
    for marker in _PARTIAL_MARKERS:
        if (root / marker).exists():
            raise CatalogError(f"cannot publish {root}: incomplete marker {marker} present")
    meta_path = root / "build_meta.json"
    if not meta_path.is_file():
        raise CatalogError(f"missing build_meta.json in {root} (nothing sealed to publish)")
    meta = _read_json_file(meta_path)
    if not isinstance(meta, Mapping):
        raise CatalogError("build_meta.json is not a JSON object")
    report_path = root / "ingest_report.json"
    metadata_rels: List[str] = []
    for key, sha_key in (
        ("shard_index_file", "shard_index_sha256"),
        ("recordings_file", "recordings_sha256"),
        ("splits_file", "splits_sha256"),
    ):
        name = meta.get(key)
        if not name:
            raise CatalogError(f"build_meta missing {key}")
        rel = _safe_rel(str(name))
        path = root / rel
        err = _file_exists_nonempty(path)
        if err:
            raise CatalogError(err)
        expected = meta.get(sha_key)
        if expected and _sha256_file(path).lower() != str(expected).lower():
            raise CatalogError(f"metadata sha256 mismatch for {rel}")
        metadata_rels.append(rel)
    if report_path.is_file():
        status, reason = _parse_report_status(_read_json_file(report_path))
        if status != "ok":
            raise CatalogError(f"refusing manifest-last upload of non-ok ingest_report: {reason}")
        metadata_rels.append("ingest_report.json")

    index_rel = _safe_rel(str(meta["shard_index_file"]))
    index_rows = _read_table_path(root / index_rel, _fmt_for(index_rel, meta))
    for row in index_rows:
        srel = _safe_rel(str(row.get("shard_relpath") or ""))
        mrel = _safe_rel(str(row.get("manifest_relpath") or ""))
        for rel, size_key in ((srel, "size_bytes"), (mrel, "manifest_size")):
            fp = root / rel
            if not fp.is_file():
                raise CatalogError(f"missing referenced file before upload: {rel}")
            exp = row.get(size_key)
            if exp is not None and fp.stat().st_size != int(exp):
                raise CatalogError(f"size mismatch for {rel} before upload")

    def _selected(rel: str) -> bool:
        parts = Path(rel).parts
        if any(part.startswith(".") for part in parts) or rel.endswith((".part", ".tmp")):
            return False
        if include and not _matches_any_pattern(rel, include):
            return False
        if exclude and _matches_any_pattern(rel, exclude):
            return False
        return True

    all_files = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and _selected(p.relative_to(root).as_posix())
    )
    commit_set = {"build_meta.json"}
    meta_set = set(metadata_rels) & set(all_files)
    payload_files = sorted(f for f in all_files if f not in meta_set and f not in commit_set)
    metadata_files = sorted(meta_set)
    if not (commit_set & set(all_files)):
        raise CatalogError("build_meta.json excluded by include/exclude patterns")
    if not payload_files:
        raise CatalogError(f"no shard payload files found under {root}")
    return [
        {
            "phase": "payload",
            "files": payload_files,
            "allow_patterns": None,
            "ignore_patterns": sorted(
                meta_set | commit_set | {".*", "*/.*", "*.part", "*.tmp", "*/*.part", "*/*.tmp"}
            ),
        },
        {
            "phase": "metadata",
            "files": metadata_files,
            "allow_patterns": list(metadata_files),
            "ignore_patterns": None,
        },
        {
            "phase": "manifest",
            "files": ["build_meta.json"],
            "allow_patterns": ["build_meta.json"],
            "ignore_patterns": None,
        },
    ]


def _remote_file_sizes(
    api: Any, repo_id: Optional[str], path_in_repo: Optional[str]
) -> Optional[Dict[str, int]]:
    if not repo_id or not hasattr(api, "get_dataset_files"):
        return None
    root_path = str(path_in_repo or "").strip("/")
    kwargs: Dict[str, Any] = {"recursive": True, "page_size": 500, "root_path": root_path}
    try:
        files = api.get_dataset_files(repo_id, **kwargs)
    except Exception:
        return None
    prefix = root_path + "/" if root_path else ""
    sizes: Dict[str, int] = {}
    for entry in files or []:
        if not isinstance(entry, Mapping):
            continue
        kind = str(entry.get("Type") or entry.get("type") or "blob").lower()
        if kind in ("tree", "dir", "directory", "folder"):
            continue
        p = _entry_path(entry) or ""
        if prefix and p.startswith(prefix):
            p = p[len(prefix):]
        elif root_path and p == root_path:
            continue
        if p:
            sizes[p] = int(_entry_size(entry) or 0)
    return sizes


def upload_manifest_last(
    api: Any,
    folder_path: Path,
    path_in_repo: Optional[str] = None,
    *,
    repo_id: Optional[str] = None,
    repo_type: str = "dataset",
    max_workers: Optional[int] = None,
    commit_message: Optional[str] = None,
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    verify: bool = True,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Upload a dataset folder to ModelScope under the manifest-last protocol.

    Phases 1 (payload) and 2 (metadata) are uploaded and verified remotely BEFORE
    phase 3 uploads ``build_meta.json``.  Because ModelScope is git-backed, the
    commit that introduces ``build_meta.json`` then contains every referenced
    payload and metadata file at its pinned revision.
    """
    root = Path(folder_path)
    phases = plan_manifest_last_phases(root, include=include, exclude=exclude)
    base_msg = commit_message or f"upload {root.name}"
    results: List[Any] = []
    phase_summaries: List[Dict[str, Any]] = []
    cumulative: List[str] = []

    for idx, phase in enumerate(phases):
        kwargs: Dict[str, Any] = {
            "folder_path": str(root),
            "repo_type": repo_type,
            "commit_message": f"{base_msg} [{phase['phase']}]",
        }
        if repo_id is not None:
            kwargs["repo_id"] = repo_id
        if path_in_repo is not None and str(path_in_repo) != "":
            kwargs["path_in_repo"] = str(path_in_repo)
        if max_workers:
            kwargs["max_workers"] = int(max_workers)
        if phase.get("allow_patterns") is not None:
            kwargs["allow_patterns"] = list(phase["allow_patterns"])
        if phase.get("ignore_patterns") is not None:
            kwargs["ignore_patterns"] = list(phase["ignore_patterns"])
        if log_fn is not None:
            log_fn(
                f"manifest-last [{phase['phase']}] uploading {len(phase['files'])} file(s) "
                f"to {repo_id or ''}:{path_in_repo or ''}"
            )
        results.append(api.upload_folder(**kwargs))
        cumulative.extend(phase["files"])
        verified = False
        is_last = idx == len(phases) - 1
        if verify and not is_last:
            sizes = _remote_file_sizes(api, repo_id, path_in_repo)
            if sizes is not None:
                missing: List[str] = []
                for rel in cumulative:
                    expected = (root / rel).stat().st_size
                    if rel not in sizes or int(sizes[rel]) != int(expected):
                        missing.append(rel)
                if missing:
                    raise CatalogError(
                        f"manifest-last abort before build_meta.json: {len(missing)} "
                        f"file(s) not verified remotely (e.g. {missing[:3]})"
                    )
                verified = True
        phase_summaries.append({
            "phase": phase["phase"], "files": len(phase["files"]), "verified": verified,
        })
    return {
        "manifest_committed": True,
        "protocol": "manifest-last",
        "phases": phase_summaries,
        "results": results,
    }


# ---------------------------------------------------------------------------
# CLI helpers


def audit_mirror(mirror: Path) -> Dict[str, Any]:
    mirror = Path(mirror)
    catalog = ShardCatalog({"kind": "modelscope_shards", "mirror_dir": str(mirror)}, mirror)
    result = catalog.poll()
    summary = {
        "mirror": str(mirror),
        "revision": result.get("revision"),
        "sequence": result.get("sequence"),
        "sealed": bool(result.get("sealed")),
        "pending": result.get("pending", []),
        "batches": result.get("batches", []),
        "counts": {
            "batches": len(result.get("batches", [])),
            "pending": len(result.get("pending", [])),
            "shards": sum(int(b.get("shard_count", 0)) for b in result.get("batches", [])),
            "windows": sum(int(b.get("window_count", 0)) for b in result.get("batches", [])),
            "bytes": sum(int(b.get("total_bytes", 0)) for b in result.get("batches", [])),
        },
    }
    return summary


def seal_mirror(
    mirror: Path,
    campaign: Optional[str],
    output_file: Optional[Path] = None,
) -> Path:
    mirror = Path(mirror)
    summary = audit_mirror(mirror)
    if summary["pending"]:
        raise CatalogError(
            f"cannot seal mirror with pending/invalid datasets: "
            f"{[p.get('dataset') for p in summary['pending']]}"
        )
    out_path = Path(output_file) if output_file else mirror / "catalog" / "SEALED.json"
    payload = {
        "version": 1,
        "sealed": True,
        "campaign": campaign,
        "sequence": summary["sequence"],
        "revision": summary["revision"],
        "sealed_at": time.time(),
        "descriptors": summary["batches"],
        "batches": summary["batches"],
        "pending": summary["pending"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="neobert.eeg.shard_catalog")
    sub = parser.add_subparsers(dest="command")
    audit = sub.add_parser("audit", help="verify and summarize a local mirror")
    audit.add_argument("--mirror", type=Path, required=True)
    audit.add_argument("--output-file", type=Path, default=None)
    seal = sub.add_parser("seal", help="write catalog/SEALED.json atomically")
    seal.add_argument("--mirror", type=Path, required=True)
    seal.add_argument("--campaign", required=True)
    seal.add_argument("--output-file", type=Path, default=None)
    upload = sub.add_parser("upload", help="upload dataset with manifest-last protocol")
    upload.add_argument("--root", type=Path, required=True, help="local dataset root directory")
    upload.add_argument("--repo-id", required=True, help="ModelScope dataset repo id, e.g. org/Data")
    upload.add_argument("--path-in-repo", default=None, help="target prefix in repo (e.g. corpus/<ds>)")
    upload.add_argument("--workers", type=int, default=None)
    upload.add_argument("--token-env", default=None, help="env var name holding ModelScope token")
    args = parser.parse_args(argv)
    if args.command == "audit":
        try:
            summary = audit_mirror(args.mirror)
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
            return 1
        text = json.dumps(summary, indent=2, sort_keys=True)
        if args.output_file:
            args.output_file.parent.mkdir(parents=True, exist_ok=True)
            args.output_file.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 1 if summary["pending"] else 0
    if args.command == "seal":
        try:
            path = seal_mirror(args.mirror, args.campaign, args.output_file)
        except Exception as exc:
            print(f"seal failed: {exc}", file=sys.stderr)
            return 1
        print(str(path))
        return 0
    if args.command == "upload":
        try:
            from modelscope.hub.api import HubApi  # type: ignore
        except ImportError:
            print("modelscope package is required for upload", file=sys.stderr)
            return 2
        token = resolve_modelscope_token({"token_env": args.token_env} if args.token_env else {})
        if not token:
            print("no ModelScope token: set MODELSCOPE_API_TOKEN or --token-env", file=sys.stderr)
            return 2
        api = HubApi()
        api.login(token)
        try:
            summary = upload_manifest_last(
                api,
                args.root,
                args.path_in_repo,
                repo_id=args.repo_id,
                max_workers=args.workers,
                log_fn=lambda msg: print(msg, file=sys.stderr, flush=True),
            )
        except Exception as exc:
            print(f"upload failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(summary["phases"], indent=2, sort_keys=True))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
