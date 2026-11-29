"""Byte-range transport for partial remote reads (RC-5 / PF-3).

This module is the *seam* between partial remote reads and whatever moves the
bytes. The range cache (:mod:`._io_engine.range_cache`) only needs an object
with the :class:`RangeSource` shape:

* ``key`` -- a stable string naming the remote object (the cache key);
* ``stat()`` -- the current :class:`SourceStat` (size + validators);
* ``read_range(start, end, expect=...)`` -- the bytes ``[start, end)`` and the
  :class:`SourceStat` the server reported with them. With ``expect`` given the
  source must raise :class:`RangeSourceChanged` instead of returning bytes of
  another version of the object.

:class:`HttpRangeSource` implements it on torchfits' own HTTP stack: the SSRF
guard resolves and pins every host (``http_util``), redirects are followed
(and re-validated) once through the urllib opener, and the ranged GETs then
reuse HTTP/1.1 keep-alive connections from a small per-host pool. Any other
transport (an object-store client, a staged-file source) only has to provide
the same three members.
"""

from __future__ import annotations

import http.client
import logging
import os
import queue
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from torchfits import http_util as _http
from torchfits.http_util import (
    HttpBlockedError,
    HttpRangeNotSatisfied,
    ValidatingRedirectHandler,
    _parse_http_content_range,
    _PinnedHTTPConnection,
    _PinnedHTTPSConnection,
    auth_headers,
    build_http_opener,
    http_request,
    http_timeout,
)

_log = logging.getLogger(__name__)

# Idle keep-alive connections kept per (scheme, host, port).
_POOL_IDLE_MAX = 16


@dataclass(frozen=True)
class SourceStat:
    """Size and version validators of one remote object."""

    size: int
    etag: str | None = None
    last_modified: str | None = None

    @property
    def strong_etag(self) -> str | None:
        """The ETag when it is a strong validator (usable in ``If-Range``)."""
        if self.etag and not self.etag.startswith("W/"):
            return self.etag
        return None

    @property
    def version(self) -> str:
        """One string that changes whenever the object does (cache identity)."""
        return f"{self.size}|{self.etag or ''}|{self.last_modified or ''}"

    def same_version(self, other: SourceStat) -> bool:
        """True unless *other* proves a different version of the object.

        Sizes must match. A validator present on both sides must match; one
        missing on either side (a CDN that drops ``ETag`` on ranged answers)
        is not proof of a change.
        """
        if self.size != other.size:
            return False
        if self.etag and other.etag and self.etag != other.etag:
            return False
        if (
            self.last_modified
            and other.last_modified
            and self.last_modified != other.last_modified
        ):
            return False
        return True


class RangeSourceChanged(OSError):
    """The remote object changed while (or since) it was being read."""


class RangeSource(Protocol):
    """What the range cache needs from a transport (see module docstring)."""

    @property
    def key(self) -> str: ...

    def stat(self) -> SourceStat: ...

    def read_range(
        self, start: int, end: int, *, expect: SourceStat | None = None
    ) -> tuple[bytes, SourceStat]: ...


def _origin(url: str) -> tuple[str, str, int]:
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    port = parts.port or (443 if scheme == "https" else 80)
    return scheme, (parts.hostname or "").lower(), port


def _uses_proxy(url: str) -> bool:
    """True when urllib would route *url* through an HTTP proxy."""
    parts = urllib.parse.urlsplit(url)
    proxies = urllib.request.getproxies()
    if parts.scheme.lower() not in proxies:
        return False
    return not urllib.request.proxy_bypass(parts.hostname or "")


class _ConnectionPool:
    """Idle HTTP/1.1 keep-alive connections for one origin.

    Connections dial only the addresses the SSRF guard pinned for the origin.
    The pool is per process: a forked worker starts with an empty one rather
    than sharing its parent's sockets.
    """

    def __init__(self, scheme: str, host: str, port: int, addrs: tuple[str, ...]):
        self.scheme = scheme
        self.host = host
        self.port = port
        self.addrs = addrs
        self._idle: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue()

    def get(self, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        try:
            idle = self._idle.get_nowait()
            idle.timeout = timeout
            if idle.sock is not None:
                idle.sock.settimeout(timeout)
            return idle, True
        except queue.Empty:
            pass
        conn: http.client.HTTPConnection
        if self.scheme == "https":
            conn = _PinnedHTTPSConnection(
                self.host, self.addrs, port=self.port, timeout=timeout
            )
        else:
            conn = _PinnedHTTPConnection(
                self.host, self.addrs, port=self.port, timeout=timeout
            )
        return conn, False

    def put(self, conn: http.client.HTTPConnection) -> None:
        if self._idle.qsize() >= _POOL_IDLE_MAX:
            conn.close()
            return
        self._idle.put(conn)

    def close(self) -> None:
        while True:
            try:
                self._idle.get_nowait().close()
            except queue.Empty:
                return


_pools_lock = threading.Lock()
_pools: dict[tuple[int, str, str, int], _ConnectionPool] = {}


def _pool_for(url: str) -> _ConnectionPool:
    scheme, host, port = _origin(url)
    key = (os.getpid(), scheme, host, port)
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            # Resolve (and SSRF-validate) once per origin and process.
            pool = _ConnectionPool(scheme, host, port, _http._resolve_public_addrs(url))
            _pools[key] = pool
        return pool


def close_connection_pools() -> None:
    """Close every idle keep-alive connection (tests, fork hygiene)."""
    with _pools_lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close()


_TCP_QUICKACK = getattr(socket, "TCP_QUICKACK", None)


def _quickack(conn: http.client.HTTPConnection) -> None:
    """Ask Linux to ACK the response at once on a reused connection.

    A keep-alive connection leaves TCP's quick-ACK start-up mode, and a
    server that writes the status line and the body separately (Nagle on
    its side) then waits for the client's delayed ACK -- 40 ms per ranged
    GET, more than a WAN round trip. The flag is not sticky, so it is set
    before every response.
    """
    sock = conn.sock
    if _TCP_QUICKACK is None or sock is None:
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, _TCP_QUICKACK, 1)
    except OSError:
        pass


def _stat_from_headers(headers: Any, total: int | None) -> SourceStat | None:
    if total is None:
        return None
    return SourceStat(
        size=int(total),
        etag=headers.get("ETag") or None,
        last_modified=headers.get("Last-Modified") or None,
    )


def _iri_to_uri(url: str) -> str:
    """Percent-encode non-ASCII characters of the path, query and fragment.

    ``http.client`` only sends ASCII request targets; CFITSIO sends the raw
    bytes, which servers decode as UTF-8 -- the same as this encoding.
    """
    if url.isascii():
        return url
    parts = urllib.parse.urlsplit(url)
    safe = "/%:@&=+$,;~!*'()?#[]"
    return urllib.parse.urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            urllib.parse.quote(parts.path, safe=safe),
            urllib.parse.quote(parts.query, safe=safe),
            urllib.parse.quote(parts.fragment, safe=safe),
        )
    )


class HttpRangeSource:
    """:class:`RangeSource` over HTTP(S) with pinned keep-alive connections.

    The first request goes through :func:`http_util.http_open`, which follows
    and re-validates redirects; later ranged GETs go straight to the final
    URL over a pooled connection (or through urllib again when a proxy is
    configured for the scheme, or when a pooled request is redirected).
    Credentials from ``TORCHFITS_HTTP_AUTHORIZATION`` / ``_TOKEN`` are sent to
    the final URL only when the redirect policy would have kept them.
    """

    def __init__(self, url: str) -> None:
        self._url = url
        self._request_url = _iri_to_uri(url)
        self._final_url: str | None = None
        self._send_auth = True
        self._lock = threading.Lock()

    @property
    def key(self) -> str:
        return self._url

    @property
    def url(self) -> str:
        return self._url

    def stat(self) -> SourceStat:
        _data, st = self.read_range(0, 1)
        return st

    # -- request helpers --------------------------------------------------

    def _range_headers(
        self, start: int, end: int, expect: SourceStat | None
    ) -> dict[str, str]:
        headers = {"Range": f"bytes={start}-{end - 1}"}
        if expect is not None:
            if_range = expect.strong_etag or expect.last_modified
            if if_range:
                headers["If-Range"] = if_range
        return headers

    def _check(
        self,
        status: int,
        headers: Any,
        data: bytes,
        start: int,
        end: int,
        expect: SourceStat | None,
        sent_if_range: bool,
    ) -> tuple[bytes, SourceStat]:
        if status == 200:
            if sent_if_range:
                # If-Range answered with the whole object: it changed.
                raise RangeSourceChanged(
                    f"{self._url}: remote file changed (If-Range answered 200)"
                )
            raise HttpRangeNotSatisfied(
                f"{self._url}: server ignored the Range request (HTTP 200)"
            )
        if status >= 400:
            raise OSError(f"{self._url}: HTTP {status}")
        if status != 206:
            raise HttpRangeNotSatisfied(
                f"{self._url}: Range not satisfied (HTTP {status}, start={start})"
            )
        parsed = _parse_http_content_range(headers.get("Content-Range"))
        if parsed is None or parsed[0] != start:
            raise HttpRangeNotSatisfied(
                f"{self._url}: invalid Content-Range "
                f"{headers.get('Content-Range')!r} for start={start}"
            )
        _rs, range_end, total = parsed
        st = _stat_from_headers(headers, total)
        if st is None:
            raise HttpRangeNotSatisfied(
                f"{self._url}: Content-Range without a total size"
            )
        if expect is not None and not expect.same_version(st):
            raise RangeSourceChanged(
                f"{self._url}: remote file changed (now {st.version!r}, "
                f"cached {expect.version!r})"
            )
        want = min(end, st.size) - start
        if len(data) != want or range_end + 1 != start + want:
            raise OSError(
                f"{self._url}: short Range body ({len(data)} bytes, "
                f"expected {want} at offset {start})"
            )
        return data, st

    def _read_via_urllib(
        self, start: int, end: int, expect: SourceStat | None
    ) -> tuple[bytes, SourceStat]:
        url = self._final_url or self._request_url
        headers = self._range_headers(start, end, expect)
        try:
            request = http_request(url, headers=headers)
            if not self._send_auth:
                # http_request adds the auth env headers: the final URL is on
                # an origin the redirect policy would not send them to.
                for name in auth_headers():
                    request.remove_header(name.capitalize())
            opener = build_http_opener()
            with opener.open(request, timeout=http_timeout()) as response:
                status = getattr(response, "status", None) or response.getcode()
                if status == 206 or status == 200 and "If-Range" in headers:
                    data = bytes(response.read(end - start)) if status == 206 else b""
                else:
                    data = b""
                final = response.geturl() if hasattr(response, "geturl") else url
                result = self._check(
                    status,
                    response.headers,
                    data,
                    start,
                    end,
                    expect,
                    "If-Range" in headers,
                )
        except (HttpBlockedError, HttpRangeNotSatisfied, RangeSourceChanged):
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                raise HttpRangeNotSatisfied(
                    f"{self._url}: Range not satisfied (HTTP 416, start={start})"
                ) from exc
            raise OSError(f"{self._url}: HTTP {exc.code}") from exc
        except OSError:
            raise
        except Exception as exc:
            raise OSError(f"{self._url}: {exc}") from exc
        with self._lock:
            if self._final_url is None:
                self._final_url = final or self._request_url
                if self._final_url != self._request_url:
                    # Same credential policy as the redirect handler.
                    self._send_auth = ValidatingRedirectHandler()._keep_credentials(
                        self._request_url, self._final_url
                    )
        return result

    def _read_pooled(
        self, start: int, end: int, expect: SourceStat | None
    ) -> tuple[bytes, SourceStat] | None:
        """One ranged GET on a keep-alive connection; ``None`` = use urllib."""
        url = self._final_url or self._request_url
        pool = _pool_for(url)
        parts = urllib.parse.urlsplit(url)
        target = parts.path or "/"
        if parts.query:
            target += "?" + parts.query
        headers = self._range_headers(start, end, expect)
        if self._send_auth:
            headers.update(auth_headers())
        headers.setdefault("User-Agent", "torchfits")
        timeout = http_timeout()
        for attempt in (0, 1):
            conn, reused = pool.get(timeout)
            try:
                conn.request("GET", target, headers=headers)
                _quickack(conn)
                response = conn.getresponse()
            except (http.client.HTTPException, ConnectionError, OSError) as exc:
                conn.close()
                if reused and attempt == 0:
                    # A keep-alive connection the server already closed.
                    continue
                raise OSError(f"{self._url}: {exc}") from exc
            try:
                status = response.status
                if status in (301, 302, 303, 307, 308):
                    response.read()
                    conn.close()
                    return None
                if status == 416:
                    response.read()
                    if response.will_close:
                        conn.close()
                    else:
                        pool.put(conn)
                    raise HttpRangeNotSatisfied(
                        f"{self._url}: Range not satisfied (HTTP 416, start={start})"
                    )
                if status == 206:
                    data = response.read()
                else:
                    # Never download a whole object by accident: drop the
                    # connection instead of draining a 200 body.
                    data = b""
                    conn.close()
                    return self._check(
                        status,
                        response.headers,
                        data,
                        start,
                        end,
                        expect,
                        "If-Range" in headers,
                    )
            except (HttpRangeNotSatisfied, RangeSourceChanged):
                raise
            except (http.client.HTTPException, OSError) as exc:
                conn.close()
                raise OSError(f"{self._url}: {exc}") from exc
            if response.will_close:
                conn.close()
            else:
                pool.put(conn)
            return self._check(
                status,
                response.headers,
                data,
                start,
                end,
                expect,
                "If-Range" in headers,
            )
        raise OSError(f"{self._url}: connection failed")  # pragma: no cover

    def open_stream(self, start: int = 0) -> tuple[Any, SourceStat]:
        """An open-ended ranged GET (``bytes=start-``), unread; and the stat.

        The caller reads as much of the body as it wants (``.read(n)``) and
        closes it. Used for a read that will consume the object from the
        start, so that its first round trip also carries the data.
        """
        url = self._final_url or self._request_url
        headers = {"Range": f"bytes={start}-"}
        try:
            request = http_request(url, headers=headers)
            if not self._send_auth:
                for name in auth_headers():
                    request.remove_header(name.capitalize())
            response = build_http_opener().open(request, timeout=http_timeout())
        except (HttpBlockedError, HttpRangeNotSatisfied):
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                raise HttpRangeNotSatisfied(
                    f"{self._url}: Range not satisfied (HTTP 416, start={start})"
                ) from exc
            raise OSError(f"{self._url}: HTTP {exc.code}") from exc
        except OSError:
            raise
        except Exception as exc:
            raise OSError(f"{self._url}: {exc}") from exc
        status = getattr(response, "status", None) or response.getcode()
        parsed = _parse_http_content_range(response.headers.get("Content-Range"))
        st = _stat_from_headers(response.headers, None if parsed is None else parsed[2])
        if status != 206 or parsed is None or parsed[0] != start or st is None:
            response.close()
            if status >= 400:
                raise OSError(f"{self._url}: HTTP {status}")
            raise HttpRangeNotSatisfied(
                f"{self._url}: Range not satisfied (HTTP {status}, start={start})"
            )
        final = response.geturl() if hasattr(response, "geturl") else url
        with self._lock:
            if self._final_url is None:
                self._final_url = final or self._request_url
                if self._final_url != self._request_url:
                    self._send_auth = ValidatingRedirectHandler()._keep_credentials(
                        self._request_url, self._final_url
                    )
        return response, st

    def read_range(
        self, start: int, end: int, *, expect: SourceStat | None = None
    ) -> tuple[bytes, SourceStat]:
        """Bytes ``[start, end)`` (clamped to the object size) and its stat."""
        if start < 0 or end <= start:
            raise ValueError(f"invalid byte range [{start}, {end})")
        if self._final_url is None or _uses_proxy(self._final_url):
            return self._read_via_urllib(start, end, expect)
        result = self._read_pooled(start, end, expect)
        if result is None:
            return self._read_via_urllib(start, end, expect)
        return result
