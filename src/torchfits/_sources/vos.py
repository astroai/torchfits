"""VOSpace source through the optional ``vos`` client (internal).

``vos.Client.copy`` checks the transfer against the node's MD5 itself, so a
download here is one copy into the temporary file (no byte-level resume: the
client restarts a broken transfer).

Clients are pooled per process (:func:`_client`): a transfer borrows an idle
one and returns it, so its TLS connections to the service and the data nodes
are reused by later files, threads and calls.
"""

from __future__ import annotations

import errno
import importlib
import os
import sys
import threading
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from torchfits.vos_uri import normalize_vos_uri

from .base import (
    CancelCheck,
    FetchResult,
    Progress,
    Source,
    SourceAuthError,
    SourceVersion,
    TransientFetchError,
    env_snapshot,
    is_transient,
    scrub_secrets,
)


def _vos_module() -> Any:
    try:
        return importlib.import_module("vos")
    except ImportError as exc:
        raise ImportError(
            "vos/vault paths require the optional 'vos' package (pip/pixi install vos)"
        ) from exc


def _loaded(name: str) -> Any:
    """Module *name* if the vos client has loaded it, else ``None`` (never
    imports: a type that was never loaded cannot have been raised)."""
    return sys.modules.get(name)


#: HTTP statuses of a vault response that a retry may cure (as for HTTP
#: sources: timeout, throttling, server errors).
_TRANSIENT_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504, 507, 509})


def _status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _wrapped(exc: BaseException) -> list[BaseException]:
    """What *exc* reports: cadcutils keeps the cause in ``orig_exception``,
    or passes it as the message (``HttpException(error)`` after its own
    retries); Python chains ``__cause__`` and ``__context__``."""
    out = []
    for inner in (
        getattr(exc, "orig_exception", None),
        getattr(exc, "_msg", None),
        exc.__cause__,
        exc.__context__,
    ):
        if isinstance(inner, BaseException) and inner is not exc:
            out.append(inner)
    return out


def _kind(exc: BaseException, depth: int = 0) -> str | None:
    """``"missing"``, ``"auth"``, ``"transient"`` or ``None`` (permanent, or
    not a transport failure) for an exception of the vos client."""
    cadc = _loaded("cadcutils.exceptions")
    requests_exc = _loaded("requests.exceptions")
    urllib3_exc = _loaded("urllib3.exceptions")
    if cadc is not None:
        if isinstance(exc, cadc.NotFoundException):
            return "missing"
        if isinstance(exc, (cadc.UnauthorizedException, cadc.ForbiddenException)):
            return "auth"
        if isinstance(exc, (cadc.TransferException, cadc.InternalServerException)):
            # TransferException: "client should ... re-try" (a read timeout
            # or a reset connection); InternalServerException: HTTP 500.
            return "transient"
    status = _status(exc)
    if status is not None:
        if status == 404:
            return "missing"
        if status in (401, 403):
            return "auth"
        return "transient" if status in _TRANSIENT_STATUS else None
    if requests_exc is not None and isinstance(
        exc,
        (
            requests_exc.ConnectionError,
            requests_exc.Timeout,
            requests_exc.ChunkedEncodingError,
        ),
    ):
        if isinstance(exc, requests_exc.SSLError):
            return None
        return "transient"
    if urllib3_exc is not None and isinstance(
        exc,
        (
            urllib3_exc.TimeoutError,
            urllib3_exc.ProtocolError,
            urllib3_exc.NewConnectionError,
        ),
    ):
        return "transient"
    if is_transient(exc):
        return "transient"
    if depth < 4:
        for inner in _wrapped(exc):
            found = _kind(inner, depth + 1)
            if found is not None:
                return found
    return None


def _raised_in_vos(exc: BaseException) -> bool:
    """True when the innermost frame of *exc* is in the vos client package."""
    frames = traceback.extract_tb(exc.__traceback__)
    origin = getattr(_loaded("vos"), "__file__", None)
    if not frames or not isinstance(origin, str):
        return False
    package = os.path.dirname(os.path.abspath(origin))
    return bool(os.path.dirname(os.path.abspath(frames[-1].filename)) == package)


def _map_error(exc: Exception, shown: str, *, copying: bool = False) -> Exception:
    """The typed error for a failure of the vos client, or *exc* itself.

    Missing nodes raise :class:`FileNotFoundError` and refused credentials
    :class:`~torchfits._sources.base.SourceAuthError`, as for HTTP sources;
    dropped connections, timeouts, throttling and server errors raise
    :class:`~torchfits._sources.base.TransientFetchError`, which the fetch
    and range-read loops retry. A ``copy`` that tried every transfer URL
    (``OSError(EFAULT)``) is transient too, and so is a ``TypeError`` from
    inside the client during a copy: the client hit it in the node lookup it
    makes after a failed transfer (``int(None)`` for a node without a
    length), and it ended a training job on CANFAR. Anything else (a
    malformed URI, a bad certificate, a full disk) is raised unchanged.
    """
    if isinstance(exc, (TransientFetchError, SourceAuthError)):
        return exc
    kind = _kind(exc)
    if kind is None and copying:
        if isinstance(exc, OSError) and exc.errno == errno.EFAULT:
            kind = "transient"
        elif isinstance(exc, TypeError) and _raised_in_vos(exc):
            kind = "transient"
    if kind is None:
        return exc
    detail = scrub_secrets(str(exc).strip().splitlines()[0] if str(exc).strip() else "")
    message = f"{shown}: {type(exc).__name__}" + (f": {detail}" if detail else "")
    if len(message) > 1000:
        message = message[:1000] + " ..."
    if kind == "missing":
        return FileNotFoundError(message)
    if kind == "auth":
        return SourceAuthError(message)
    return TransientFetchError(message)


#: What a ``vos.Client()`` authenticates and connects with: the process, the
#: environment it reads, and the proxy certificate's stamp (``cadc-get-cert``
#: renews it in place); with the client class, these key the idle pool.
_ENV = ("HOME", "VOSPACE_CERTFILE", "VOSPACE_WEBSERVICE", "LOCAL_VOSPACE_WEBSERVICE")
#: Idle clients kept per process (one per concurrent transfer is reused).
_MAX_IDLE = 64

_idle: list[Any] = []
_idle_key: tuple[Any, ...] | None = None
_idle_lock = threading.Lock()


def _reset_pool_in_child() -> None:
    # A forked child (a DataLoader worker) inherits the lock in whatever
    # state another thread of the parent held it: a held one would block
    # the child's first transfer forever. The parent's clients are never
    # reused there (the pool is keyed by pid); start empty.
    global _idle_key, _idle_lock
    _idle_lock = threading.Lock()
    _idle.clear()
    _idle_key = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pool_in_child)


def _client_key(client_class: Any) -> tuple[Any, ...]:
    env = env_snapshot(_ENV)
    # The certificate the client reads: VOSPACE_CERTFILE, else the proxy
    # cadc-get-cert writes under HOME.
    path = os.environ.get("VOSPACE_CERTFILE") or os.path.join(
        os.environ.get("HOME") or "", ".ssl", "cadcproxy.pem"
    )
    try:
        st = os.stat(path)
        cert: tuple[int, int, int] | None = (st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        cert = None
    return (os.getpid(), env, cert, client_class)


@contextmanager
def _client() -> Iterator[Any]:
    """An idle ``vos.Client`` of this process, or a new one, returned to the
    idle pool afterwards.

    A new client per file set up TLS sessions to the service and a data node
    again for every file: 128 small files took 9.2 s at 8 concurrent
    transfers from outside CANFAR, against 3.7 s for the ``vos`` client's own
    copy loop (#299). A client serves one transfer at a time: shared by 32
    threads, its connection pool (10 per host) discarded connections with a
    warning each.
    """
    global _idle_key
    client_class = _vos_module().Client
    key = _client_key(client_class)
    client = None
    with _idle_lock:
        if _idle_key != key:
            _idle.clear()
            _idle_key = key
        elif _idle:
            client = _idle.pop()
    if client is None:
        client = client_class()
    yield client
    # Not on an error: a client whose transfer failed is dropped.
    with _idle_lock:
        if _idle_key == key and len(_idle) < _MAX_IDLE:
            _idle.append(client)


class VosSource(Source):
    """``vos:`` / ``vos://`` / ``vault:`` URI."""

    def __init__(self, uri: str) -> None:
        super().__init__(uri)
        self.full_uri = normalize_vos_uri(uri)

    @property
    def cache_key(self) -> str:
        # Short and long forms share one cache entry.
        return self.full_uri

    def stat(self) -> SourceVersion:
        try:
            with _client() as client:
                node = client.get_node(self.full_uri, force=True)
        except Exception as exc:
            mapped = _map_error(exc, self.display)
            if mapped is exc:
                raise
            raise mapped from exc
        props = getattr(node, "props", {}) or {}
        length = props.get("length")
        try:
            size = int(length) if length is not None else None
        except (TypeError, ValueError):
            size = None
        if size is not None and size < 0:
            size = None  # "-1": the service does not know it; not a size
        tag = props.get("MD5") or props.get("date")
        return SourceVersion(size, str(tag) if tag else None)

    def read_range(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        try:
            with _client() as client:
                handle = client.open(
                    self.full_uri,
                    view="data",
                    byte_range=f"bytes={offset}-{offset + length - 1}",
                )
                try:
                    data = bytes(handle.read(length))
                finally:
                    handle.close()
        except Exception as exc:
            mapped = _map_error(exc, self.display)
            if mapped is exc:
                raise
            raise mapped from exc
        if len(data) < length:
            # Shorter only at the end of the object; anywhere else the body
            # was cut short.
            size = self.stat().size
            if size is None or offset + len(data) < min(size, offset + length):
                raise TransientFetchError(
                    f"{self.display}: short range body ({len(data)} of "
                    f"{length} bytes at offset {offset}, object size {size})"
                )
        return data

    def download(
        self,
        tmp: Path,
        *,
        check: CancelCheck | None = None,
        progress: Progress | None = None,
    ) -> FetchResult:
        if tmp.exists():
            tmp.unlink()
        try:
            with _client() as client:
                client.copy(self.full_uri, str(tmp))
        except Exception as exc:
            mapped = _map_error(exc, self.display, copying=True)
            if mapped is exc:
                raise
            raise mapped from exc
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise OSError(f"{self.display}: vos copy produced empty file")
        size = tmp.stat().st_size
        if progress is not None:
            progress(size)
        return FetchResult(framed=True, version=SourceVersion(size, None))
