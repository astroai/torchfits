"""Object-store source through the optional ``obstore`` package (internal, RC-1).

``s3://`` (and ``s3a://``), ``gs://`` and ``az://`` / ``abfs[s]://`` URLs go
through `obstore <https://developmentseed.org/obstore/>`_ (Python bindings to
the Rust ``object_store`` crate), installed with ``pip install
torchfits[cloud]``. Credentials and endpoints come from obstore's standard
chains: environment variables (``AWS_ACCESS_KEY_ID``, ``AWS_ENDPOINT_URL``,
``GOOGLE_APPLICATION_CREDENTIALS``, ``AZURE_STORAGE_ACCOUNT_NAME``, ...),
instance metadata / workload identity, and web-identity tokens. torchfits never
logs them and scrubs their values from error messages.

Objects of :data:`PARALLEL_MIN_BYTES` or more are fetched as concurrent Range
GETs pinned to the object's ETag (``If-Match``), written in place with
``pwrite``; smaller ones stream, resuming a partial with an offset GET pinned
to the same ETag.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import threading
import urllib.parse
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .base import (
    SECRET_ENV_VARS,
    CancelCheck,
    FetchResult,
    Progress,
    Source,
    SourceAuthError,
    SourceVersion,
    TransientFetchError,
    scrub_secrets,
)

OBJECT_STORE_SCHEMES: tuple[str, ...] = (
    "s3",
    "s3a",
    "gs",
    "az",
    "azure",
    "abfs",
    "abfss",
)

#: Objects at least this large are fetched as concurrent ranged parts.
PARALLEL_MIN_BYTES = 32 * 1024 * 1024
#: Size of one ranged part.
PART_BYTES = 16 * 1024 * 1024
#: Concurrent ranged GETs for one object.
STREAMS = 8
_STREAM_CHUNK = 8 * 1024 * 1024
# A whole-object stream must finish within one request timeout.
_REQUEST_TIMEOUT = timedelta(seconds=600)

_stores: dict[tuple[str, str, str], Any] = {}
_stores_lock = threading.Lock()


def is_object_store_url(path: str) -> bool:
    if not isinstance(path, str):
        return False
    scheme, sep, rest = path.partition("://")
    return bool(sep) and bool(rest) and scheme.lower() in OBJECT_STORE_SCHEMES


def obstore_module() -> Any:
    try:
        return importlib.import_module("obstore")
    except ImportError as exc:
        raise ImportError(
            "s3://, gs:// and az:// URLs need the optional 'obstore' package: "
            "pip install 'torchfits[cloud]' (or pixi add obstore)"
        ) from exc


def _credential_fingerprint() -> str:
    """Digest of the environment a store was built from.

    A store caches its static credentials; rebuilding it when they change
    (rotated or refreshed keys) keeps a long-lived process from failing
    with the old ones. Only a digest is kept, never the values.
    """
    names = sorted(
        n
        for n in os.environ
        if n.startswith(("AWS_", "GOOGLE_", "AZURE_")) or n in SECRET_ENV_VARS
    )
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode())
        h.update(b"\0")
        h.update(os.environ.get(name, "").encode())
        h.update(b"\0")
    return h.hexdigest()


def _split_url(uri: str) -> tuple[str, str, str]:
    parts = urllib.parse.urlsplit(uri)
    scheme = parts.scheme.lower()
    bucket = parts.netloc
    key = urllib.parse.unquote(parts.path.lstrip("/"))
    if not bucket or not key:
        raise ValueError(f"{uri}: expected {scheme}://<bucket>/<key>")
    return scheme, bucket, key


_ALLOW_HTTP_ENV = {
    "s3": "AWS_ALLOW_HTTP",
    "s3a": "AWS_ALLOW_HTTP",
    "gs": "GOOGLE_ALLOW_HTTP",
    "az": "AZURE_ALLOW_HTTP",
    "azure": "AZURE_ALLOW_HTTP",
    "abfs": "AZURE_ALLOW_HTTP",
    "abfss": "AZURE_ALLOW_HTTP",
}


def _client_options(scheme: str) -> dict[str, Any]:
    """HTTP client options; explicit options replace obstore's environment
    reading, so the plain-HTTP opt-in (local MinIO/Azurite endpoints) is
    carried over from it."""
    options: dict[str, Any] = {"timeout": _REQUEST_TIMEOUT}
    flag = os.environ.get(_ALLOW_HTTP_ENV.get(scheme, ""), "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        options["allow_http"] = True
    return options


def _store_for(scheme: str, bucket: str) -> Any:
    fingerprint = _credential_fingerprint()
    cache_key = (scheme, bucket, fingerprint)
    with _stores_lock:
        store = _stores.get(cache_key)
        if store is not None:
            return store
    obstore_module()
    from_url: Any = importlib.import_module("obstore.store").from_url
    try:
        store = from_url(
            f"{scheme}://{bucket}",
            client_options=_client_options(scheme),
            # torchfits retries whole transfers itself (resuming); obstore's
            # own per-request retries stay short so a failure surfaces fast.
            retry_config={"max_retries": 2, "retry_timeout": timedelta(seconds=30)},
        )
    except Exception as exc:
        raise OSError(
            f"{scheme}://{bucket}: cannot configure object store: "
            f"{scrub_secrets(str(exc))}"
        ) from None
    with _stores_lock:
        # Drop stores built from an older environment for this bucket.
        for old in [k for k in _stores if k[:2] == (scheme, bucket)]:
            del _stores[old]
        _stores[cache_key] = store
    return store


def _map_error(exc: BaseException, shown: str) -> OSError:
    """Typed, secret-free error for an obstore failure."""
    try:
        from obstore import exceptions as obx
    except ImportError:  # pragma: no cover - obstore is present if we got here
        obx = None  # type: ignore[assignment]
    # obstore appends a multi-line "Debug source:" dump; the first paragraph
    # names the operation, status and server message.
    detail = str(exc).split("\n\nDebug source:", 1)[0].strip()
    message = f"{shown}: {scrub_secrets(detail)}"
    if len(message) > 1000:
        message = message[:1000] + " ..."
    if isinstance(exc, FileNotFoundError):
        return FileNotFoundError(message)
    if isinstance(exc, PermissionError):
        return SourceAuthError(message)
    if obx is not None:
        if isinstance(exc, obx.NotFoundError):
            return FileNotFoundError(message)
        if isinstance(exc, (obx.PermissionDeniedError, obx.UnauthenticatedError)):
            return SourceAuthError(message)
        if isinstance(exc, obx.PreconditionError):
            # The object changed between parts (ETag no longer matches).
            return TransientFetchError(message + " (object changed during fetch)")
    text = detail.lower()
    if any(
        marker in text
        for marker in (
            "invalidaccesskeyid",
            "signaturedoesnotmatch",
            "expiredtoken",
            "token has expired",
            "accessdenied",
            "access denied",
            "forbidden",
            "403",
            "401",
        )
    ):
        return SourceAuthError(message)
    if any(
        marker in text
        for marker in (
            "timed out",
            "timeout",
            "connection",
            "reset",
            "broken pipe",
            "slowdown",
            "slow down",
            "throttl",
            "too many requests",
            "429",
            "500",
            "502",
            "503",
            "504",
            "server error",
            "incomplete",
            "unexpected eof",
            "error decoding response body",
        )
    ):
        return TransientFetchError(message)
    return OSError(message)


def _version_from_meta(meta: Any) -> SourceVersion:
    size = meta.get("size") if hasattr(meta, "get") else None
    tag = None
    if hasattr(meta, "get"):
        tag = meta.get("e_tag") or meta.get("version")
        if not tag and meta.get("last_modified") is not None:
            tag = str(meta.get("last_modified"))
    return SourceVersion(int(size) if size is not None else None, tag)


class ObjectStoreSource(Source):
    """``s3://bucket/key``, ``gs://bucket/key`` or ``az://container/key``."""

    def __init__(self, uri: str) -> None:
        super().__init__(uri)
        self.scheme, self.bucket, self.key = _split_url(uri)

    @property
    def cache_key(self) -> str:
        scheme = "s3" if self.scheme == "s3a" else self.scheme
        return f"{scheme}://{self.bucket}/{self.key}"

    @property
    def display(self) -> str:
        return self.cache_key

    def _store(self) -> Any:
        return _store_for(self.scheme, self.bucket)

    def stat(self) -> SourceVersion:
        obs = obstore_module()
        try:
            return _version_from_meta(obs.head(self._store(), self.key))
        except Exception as exc:
            raise _map_error(exc, self.display) from None

    def read_range(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        obs = obstore_module()
        try:
            return bytes(
                obs.get_range(self._store(), self.key, start=offset, length=length)
            )
        except Exception as exc:
            if "range" in str(exc).lower() and offset > 0:
                return b""  # start at/after EOF
            raise _map_error(exc, self.display) from None

    def download(
        self,
        tmp: Path,
        *,
        check: CancelCheck | None = None,
        progress: Progress | None = None,
    ) -> FetchResult:
        obs = obstore_module()
        store = self._store()
        meta_path = Path(str(tmp) + ".meta")
        try:
            version = _version_from_meta(obs.head(store, self.key))
        except Exception as exc:
            raise _map_error(exc, self.display) from None
        size = version.size or 0
        etag = version.tag
        start = 0
        if tmp.is_file() and etag:
            try:
                stored = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                stored = {}
            if isinstance(stored, dict) and stored.get("etag") == etag:
                start = min(tmp.stat().st_size, size)
        meta_path.write_text(json.dumps({"etag": etag}))
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT, 0o644)
        try:
            os.ftruncate(fd, start)
            if progress is not None and start:
                progress(start)
            if size - start >= PARALLEL_MIN_BYTES and STREAMS > 1:
                self._parallel(obs, store, fd, start, size, etag, check, progress)
            elif size > start:
                self._stream(obs, store, fd, start, etag, check, progress)
            os.fsync(fd)
        finally:
            os.close(fd)
        got = tmp.stat().st_size
        if got != size:
            raise TransientFetchError(
                f"{self.display}: short download ({got} bytes, expected {size})"
            )
        return FetchResult(framed=True, version=version)

    def _options(self, etag: str | None, rng: Any) -> dict[str, Any]:
        options: dict[str, Any] = {"range": rng}
        if etag:
            options["if_match"] = etag
        return options

    def _stream(
        self,
        obs: Any,
        store: Any,
        fd: int,
        start: int,
        etag: str | None,
        check: CancelCheck | None,
        progress: Progress | None,
    ) -> None:
        try:
            result = obs.get(
                store, self.key, options=self._options(etag, {"offset": start})
            )
            offset = start
            for chunk in result.stream(min_chunk_size=_STREAM_CHUNK):
                if check is not None:
                    check()
                view = memoryview(chunk)
                written = 0
                while written < len(view):
                    written += os.pwrite(fd, view[written:], offset + written)
                offset += len(view)
                if progress is not None:
                    progress(len(view))
        except OSError:
            raise
        except Exception as exc:
            raise _map_error(exc, self.display) from None

    def _parallel(
        self,
        obs: Any,
        store: Any,
        fd: int,
        start: int,
        size: int,
        etag: str | None,
        check: CancelCheck | None,
        progress: Progress | None,
    ) -> None:
        # Parts are written in place, so the partial is not a contiguous
        # prefix until every part lands: resume only from the first part
        # boundary (the kept size is truncated back on failure).
        os.ftruncate(fd, size)
        parts = [
            (off, min(off + PART_BYTES, size)) for off in range(start, size, PART_BYTES)
        ]
        done: list[bool] = [False] * len(parts)

        def fetch(index: int) -> None:
            if check is not None:
                check()
            lo, hi = parts[index]
            try:
                data = obs.get(
                    store, self.key, options=self._options(etag, (lo, hi))
                ).bytes()
            except Exception as exc:
                raise _map_error(exc, self.display) from None
            view = memoryview(data)
            if len(view) != hi - lo:
                raise TransientFetchError(
                    f"{self.display}: short part at {lo} ({len(view)} of {hi - lo} bytes)"
                )
            written = 0
            while written < len(view):
                written += os.pwrite(fd, view[written:], lo + written)
            done[index] = True
            if progress is not None:
                progress(len(view))

        pool = ThreadPoolExecutor(STREAMS, thread_name_prefix="torchfits-get")
        try:
            for future in [pool.submit(fetch, i) for i in range(len(parts))]:
                future.result()
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            # Keep the longest completed prefix for a resumed attempt.
            keep = start
            for (lo, hi), ok in zip(parts, done):
                if not ok:
                    break
                keep = hi
            os.ftruncate(fd, keep)
            raise
        finally:
            pool.shutdown(wait=True)
