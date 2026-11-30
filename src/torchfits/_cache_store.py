"""Tiered, budgeted disk cache for fetched FITS files (internal, RC-3).

Layout. Each managed cache directory (a *tier*) holds flat entries named
``<sha256(key)[:32]><suffix>`` -- the names earlier releases used, so existing
caches stay valid -- where ``key`` is the source's canonical, secret-free URI.
Beside an entry live its hidden sidecar ``.<name>.json`` (source URI, the
version it was fetched at, size, pin flag; its mtime is the LRU clock), its
lock ``.<name>.lock`` and, while a transfer runs, ``<name>[.<host>].partial``
plus ``.partial.meta`` (resume validators). An entry is identified by its
source URI and validated against the source version recorded in the sidecar.

Tiers. The *shared* tier is :func:`torchfits.cache.remote_cache_root`
(``TORCHFITS_REMOTE_CACHE`` or ``$TORCHFITS_CACHE_DIR/remote``): it persists
across jobs and may sit on a shared filesystem. The node-local *fast* tier is
``TORCHFITS_LOCAL_CACHE`` or, when unset, auto-detected: ``$SLURM_TMPDIR``, the
per-job ``$TMPDIR`` under PBS/LSF/SGE, or CANFAR's ``/scratch``. With a local
tier, a fetch lands in the shared tier once and is copied to the local tier;
reads use the local copy. ``TORCHFITS_LOCAL_CACHE=off`` disables it.

Safety. A transfer writes a partial file under an exclusive ``flock`` on the
entry, so one process per node fetches and every other waits and then reuses
the result; on the shared tier partial names carry the host name, so nodes
whose filesystem does not propagate ``flock`` never write one partial. A
payload is promoted with an atomic rename only after it is proven complete
(framing, FITS structure walk, ``DATASUM`` when present); a kill at any point
leaves the previous state or a resumable partial, never a corrupt entry.

Budget. ``TORCHFITS_CACHE_MAX_BYTES`` (``500G``, ``2T``, plain bytes) caps each
managed tier; after every promotion the least recently used unpinned entries
are evicted. A full disk (``ENOSPC``/``EDQUOT``) evicts and retries once, then
raises :class:`CacheFullError`. ``TORCHFITS_OFFLINE=1`` serves cached entries
and never fetches.
"""

from __future__ import annotations

import bz2
import errno
import fnmatch
import gzip
import hashlib
import io
import json
import logging
import os
import secrets
import socket
import threading
import time
import urllib.parse
import zipfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import fcntl as _fcntl
except ImportError:  # e.g. Windows: isolation comes from unique temp names
    _fcntl = None  # type: ignore[assignment]

from torchfits import _posix
from torchfits._fits_structure import FITS_BLOCK, FITS_CARD
from torchfits._fits_structure import FitsStructureError as _FitsStructureError
from torchfits._fits_structure import hdu_data_size as _hdu_data_size
from torchfits._fits_structure import walk_fits_hdus as _walk_fits_hdus
from torchfits._sources import base as _base
from torchfits._sources.base import (
    CacheFullError,
    FetchResult,
    IntegrityError,
    OfflineError,
    Source,
    SourceVersion,
    is_disk_full,
    is_transient,
    redact_uri,
)
from torchfits.cache import remote_cache_root

_log = logging.getLogger("torchfits.cache")

CancelCheck = Callable[[], None]
MakeDir = Callable[[Path], None]
Progress = Callable[[int], None]

# --------------------------------------------------------------------------
# Configuration (environment; ``torchfits.cache.set_cache_policy`` sets these).

_OFF = frozenset({"0", "off", "no", "false", "none", "disable", "disabled"})
_SIZE_UNITS = {
    "": 1,
    "B": 1,
    "K": 1024,
    "KB": 1024,
    "KIB": 1024,
    "M": 1024**2,
    "MB": 1024**2,
    "MIB": 1024**2,
    "G": 1024**3,
    "GB": 1024**3,
    "GIB": 1024**3,
    "T": 1024**4,
    "TB": 1024**4,
    "TIB": 1024**4,
}


def parse_size(text: str | int | None) -> int | None:
    """``"500G"`` / ``"1.5T"`` / ``"1048576"`` -> bytes (binary units); None if blank."""
    if text is None:
        return None
    if isinstance(text, int):
        if text < 0:
            raise ValueError(f"size must be >= 0, got {text}")
        return text
    raw = str(text).strip().upper().replace(" ", "")
    if not raw:
        return None
    number = raw.rstrip("KMGTIB")
    unit = raw[len(number) :]
    if unit not in _SIZE_UNITS or not number:
        raise ValueError(f"cannot parse size {text!r} (use e.g. 500G, 2T, 1048576)")
    value = float(number)
    if value < 0:
        raise ValueError(f"size must be >= 0, got {text!r}")
    return int(value * _SIZE_UNITS[unit])


def max_bytes() -> int | None:
    """Per-tier budget from ``TORCHFITS_CACHE_MAX_BYTES`` (None: unlimited)."""
    raw = os.environ.get("TORCHFITS_CACHE_MAX_BYTES", "").strip()
    if not raw:
        return None
    try:
        return parse_size(raw)
    except ValueError:
        _log.warning("ignoring unusable TORCHFITS_CACHE_MAX_BYTES=%r", raw)
        return None


def offline() -> bool:
    if _base.env_snapshot(_OFFLINE_ENV)[0] is None:
        return False  # the common case, without decoding the environment
    return os.environ.get("TORCHFITS_OFFLINE", "").strip().lower() not in ("", *_OFF)


_OFFLINE_ENV = ("TORCHFITS_OFFLINE",)


def verify_datasum_enabled() -> bool:
    return os.environ.get("TORCHFITS_CACHE_VERIFY", "").strip().lower() not in _OFF


def require_online(display: str) -> None:
    if offline():
        raise OfflineError(
            errno.ENOENT,
            f"{display}: not in the torchfits cache and TORCHFITS_OFFLINE is set",
        )


# Fast-tier detection. Paths are module attributes so tests can redirect them.
_CANFAR_ARC = Path("/arc")
_CANFAR_SCRATCH = Path("/scratch")
_JOB_SCHEDULER_SENTINELS = ("PBS_JOBID", "LSB_JOBID", "SGE_JOB_ID")


def _writable_dir(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


_LOCAL_ENV = (
    "TORCHFITS_LOCAL_CACHE",
    "SLURM_TMPDIR",
    "TMPDIR",
    *_JOB_SCHEDULER_SENTINELS,
)
_local_memo: dict[tuple[Any, ...], tuple[Path | None, str]] = {}


def local_tier_root() -> tuple[Path | None, str]:
    """``(root, why)`` of the node-local fast tier, or ``(None, why-not)``.

    Memoized per environment snapshot: dataset items resolve through here,
    and the probe stats a few directories.
    """
    snapshot = (
        _base.env_snapshot(_LOCAL_ENV),
        str(_CANFAR_ARC),
        str(_CANFAR_SCRATCH),
    )
    hit = _local_memo.get(snapshot)
    if hit is not None:
        return hit
    result = _detect_local_tier_root()
    _local_memo[snapshot] = result
    return result


def _detect_local_tier_root() -> tuple[Path | None, str]:
    raw = os.environ.get("TORCHFITS_LOCAL_CACHE", "").strip()
    if raw.lower() in _OFF:
        return None, "TORCHFITS_LOCAL_CACHE=off"
    if raw:
        return Path(raw).expanduser(), "TORCHFITS_LOCAL_CACHE"
    slurm = os.environ.get("SLURM_TMPDIR", "").strip()
    if slurm and _writable_dir(Path(slurm)):
        return Path(slurm) / "torchfits-cache", "SLURM_TMPDIR"
    tmpdir = os.environ.get("TMPDIR", "").strip()
    if (
        tmpdir
        and any(os.environ.get(v) for v in _JOB_SCHEDULER_SENTINELS)
        and Path(tmpdir).resolve() != Path("/tmp")
        and _writable_dir(Path(tmpdir))
    ):
        return Path(tmpdir) / "torchfits-cache", "job TMPDIR"
    if _CANFAR_ARC.is_dir() and _writable_dir(_CANFAR_SCRATCH):
        return _CANFAR_SCRATCH / "torchfits-cache", "CANFAR /scratch"
    return None, "no node-local storage detected"


@dataclass(frozen=True)
class Tier:
    """One managed cache directory."""

    root: Path
    kind: str  # "local" | "shared" | "dir" (an explicit cache_dir)
    max_bytes: int | None = None


_TIER_ENV = (
    "TORCHFITS_CACHE_MAX_BYTES",
    "TORCHFITS_REMOTE_CACHE",
    "TORCHFITS_CACHE_DIR",
    "XDG_CACHE_HOME",
    "HOME",
    *_LOCAL_ENV,
)
_tiers_memo: dict[tuple[Any, ...], tuple[Tier, ...]] = {}


def tiers() -> list[Tier]:
    """Managed tiers, fastest first: ``[local?, shared]``.

    Memoized per environment snapshot: every fetch asks several times
    (partial name, upstream tier, budget), and each answer otherwise costs
    a dozen environment lookups and path constructions.
    """
    snapshot = (
        _base.env_snapshot(_TIER_ENV),
        str(_CANFAR_ARC),
        str(_CANFAR_SCRATCH),
    )
    hit = _tiers_memo.get(snapshot)
    if hit is not None:
        return list(hit)
    budget = max_bytes()
    shared = Tier(remote_cache_root(), "shared", budget)
    local_root, _why = local_tier_root()
    out: tuple[Tier, ...]
    if local_root is not None and not _same_dir(local_root, shared.root):
        out = (Tier(local_root, "local", budget), shared)
    else:
        out = (shared,)
    if len(_tiers_memo) > 64:
        _tiers_memo.clear()
    _tiers_memo[snapshot] = out
    return list(out)


_same_dir_memo: dict[tuple[str, str], bool] = {}


def _same_dir(a: Path, b: Path) -> bool:
    """*a* and *b* name one directory (memoized: every fetch asks which tier
    its entry is in several times, and each answer costs two ``realpath``)."""
    key = (str(a), str(b))
    hit = _same_dir_memo.get(key)
    if hit is not None:
        return hit
    try:
        same = a.resolve() == b.resolve()
    except OSError:
        return a == b
    if len(_same_dir_memo) > 4096:
        _same_dir_memo.clear()
    _same_dir_memo[key] = same
    return same


def tier_of(path: Path) -> Tier | None:
    parent = path.parent
    for tier in tiers():
        if _same_dir(parent, tier.root):
            return tier
    return None


# --------------------------------------------------------------------------
# Counters (merged into torchfits.cache.get_cache_stats()).

_stats: dict[str, float] = {
    "remote_hits": 0,
    "remote_misses": 0,
    "remote_fetches": 0,
    "remote_bytes_fetched": 0,
    "remote_fetch_seconds": 0.0,
    "remote_ttfb_seconds": 0.0,
    "remote_retries": 0,
    "remote_errors": 0,
    "remote_evictions": 0,
    "decoded_hits": 0,
    "decoded_derivations": 0,
}
# Per source (scheme://host): [transfers, bytes, seconds, ttfb sum, ttfb n].
# Written once per transfer (never on a cache hit), so the lock is never on a
# warm read's path.
_sources: dict[str, list[float]] = {}
_stats_lock = threading.Lock()


def count(name: str, amount: float = 1) -> None:
    with _stats_lock:
        _stats[name] = _stats.get(name, 0) + amount


def source_label(key: str) -> str:
    """``scheme://host[:port]`` of a cache key (never a path or credential);
    ``"file"`` for filesystem sources."""
    try:
        parts = urllib.parse.urlsplit(key)
        if parts.scheme in ("", "file"):
            return "file"
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return "unknown"
    return f"{parts.scheme}://{host}{port}"


def record_transfer(
    key: str,
    display: str,
    nbytes: int,
    seconds: float,
    *,
    ttfb: float | None = None,
    what: str = "fetched",
) -> None:
    """Account one completed transfer (a whole object or a byte range) under
    the :func:`source_label` of its cache *key*, and log it at ``DEBUG``
    (*display* is the redacted URI)."""
    label = source_label(key)
    with _stats_lock:
        row = _sources.get(label)
        if row is None:
            row = _sources[label] = [0, 0, 0.0, 0.0, 0]
        row[0] += 1
        row[1] += nbytes
        row[2] += seconds
        if ttfb is not None:
            row[3] += ttfb
            row[4] += 1
    if _log.isEnabledFor(logging.DEBUG):
        rate = nbytes / seconds / 1e6 if seconds > 0 else float("inf")
        first = "" if ttfb is None else f", first byte {ttfb * 1e3:.1f} ms"
        _log.debug(
            "%s %s: %d bytes in %.3f s (%.1f MB/s%s)",
            what,
            display,
            nbytes,
            seconds,
            rate,
            first,
        )


def stats() -> dict[str, Any]:
    with _stats_lock:
        out: dict[str, Any] = dict(_stats)
        rows = {label: list(row) for label, row in _sources.items()}
    out["remote_sources"] = {
        label: {
            "transfers": int(n),
            "bytes": int(nbytes),
            "seconds": seconds,
            "bytes_per_second": nbytes / seconds if seconds > 0 else 0.0,
            "mean_ttfb_seconds": ttfb / n_ttfb if n_ttfb else None,
        }
        for label, (n, nbytes, seconds, ttfb, n_ttfb) in sorted(rows.items())
    }
    return out


def reset_stats() -> None:
    with _stats_lock:
        for name in _stats:
            _stats[name] = 0
        _sources.clear()


# --------------------------------------------------------------------------
# Names.


def entry_name(key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    suffix = Path(key.split("?", 1)[0]).suffix or ".fits"
    if len(suffix) > 16:
        suffix = ".fits"
    return f"{digest}{suffix}"


def entry_path(key: str, root: Path) -> Path:
    return root / entry_name(key)


def sidecar_path(entry: Path) -> Path:
    return entry.parent / f".{entry.name}.json"


def lock_path(entry: Path) -> Path:
    return entry.parent / f".{entry.name}.lock"


_HOST_TOKEN = "".join(
    c if c.isalnum() or c in "-_" else "_" for c in socket.gethostname()
)[:64]


def partial_path(entry: Path) -> Path:
    """In-flight download file for *entry*.

    Shared canonical name under the cross-process lock so later processes
    can resume an interrupted transfer (host-qualified on the shared tier,
    whose filesystem may not carry ``flock`` between nodes); unique
    per-attempt names where no lock primitive exists (no ``fcntl``, or a
    filesystem that refuses ``flock``).
    """
    if _fcntl is not None and str(entry.parent) not in _lockless_dirs:
        tier = tier_of(entry)
        if tier is not None and tier.kind == "shared" and _HOST_TOKEN:
            return entry.with_suffix(entry.suffix + f".{_HOST_TOKEN}.partial")
        return entry.with_suffix(entry.suffix + ".partial")
    token = f"{os.getpid()}.{threading.get_ident():x}"
    return entry.with_suffix(entry.suffix + f".{token}.partial")


def is_entry_name(name: str) -> bool:
    if name.startswith(".") or len(name) < 34:
        return False
    head, dot = name[:32], name[32:33]
    if dot != "." or any(c not in "0123456789abcdef" for c in head):
        return False
    return not (name.endswith(".partial") or name.endswith(".meta"))


# --------------------------------------------------------------------------
# Locks.

# Directories whose filesystem refused flock (see _sources.base.
# flock_unsupported): entries there use per-attempt partial names.
_lockless_dirs: set[str] = set()


def _lockless(entry: Path) -> bool:
    return _fcntl is None or str(entry.parent) in _lockless_dirs


_LOCK_FLAGS = os.O_CREAT | os.O_RDWR | _base.O_NOFOLLOW | _base.O_CLOEXEC
_thread_locks: dict[str, threading.Lock] = {}
_thread_locks_guard = threading.Lock()


class HeldLock:
    """An acquired :func:`entry_lock`, releasable from any thread.

    A batch fetches a small object under the entry lock on a transfer thread
    and hands the body -- lock still held -- to the one thread that promotes
    it (:func:`promote_small`).
    """

    __slots__ = ("_lock", "_fd")

    def __init__(self, lock: threading.Lock, fd: int | None) -> None:
        self._lock: threading.Lock | None = lock
        self._fd = fd

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None and _fcntl is not None:
            _base.flock_released(fd)
            try:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)
        lock, self._lock = self._lock, None
        if lock is not None:
            lock.release()


def acquire_entry_lock(entry: Path, make_dir: MakeDir | None = None) -> HeldLock:
    """Take :func:`entry_lock` without a ``with`` block (see :class:`HeldLock`)."""
    with _thread_locks_guard:
        lock = _thread_locks.setdefault(str(entry), threading.Lock())
    lock.acquire()
    try:
        if _lockless(entry):
            return HeldLock(lock, None)
        _ensure_dir(entry.parent, make_dir)
        path = lock_path(entry)
        fd = _posix.open(path, _LOCK_FLAGS, 0o644)
        try:
            locked = _base.flock_exclusive(_fcntl, fd, path)
        except BaseException:
            os.close(fd)
            raise
        if not locked:
            os.close(fd)
            _lockless_dirs.add(str(entry.parent))
            return HeldLock(lock, None)
        return HeldLock(lock, fd)
    except BaseException:
        lock.release()
        raise


@contextmanager
def entry_lock(entry: Path, make_dir: MakeDir | None = None) -> Iterator[None]:
    """Exclusive in-process and cross-process lock on *entry* (``flock``).

    Only one writer at a time may touch an entry's partial file; every other
    process either finds the finished entry after acquiring the lock or joins
    the in-flight transfer. On platforms without ``fcntl`` (Windows) only the
    thread lock applies and writer isolation comes from unique temp names.
    """
    held = acquire_entry_lock(entry, make_dir)
    try:
        yield
    finally:
        held.release()


def _reset_thread_locks_in_child() -> None:
    # A forked child (a DataLoader worker) inherits these locks in whatever
    # state the parent's threads held them, e.g. mid-prefetch: a held one
    # would block the child forever. The child has no such threads; start
    # with fresh locks (the cross-process flock still serialises writers).
    global _thread_locks_guard, _stats_lock
    _thread_locks_guard = threading.Lock()
    _thread_locks.clear()
    _stats_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_thread_locks_in_child)


def _try_entry_lock(entry: Path) -> int | None:
    """Non-blocking flock for eviction; ``None`` when someone holds it."""
    if _lockless(entry):
        return -1
    try:
        fd = _posix.open(lock_path(entry), _LOCK_FLAGS, 0o644)
    except OSError:
        return None
    try:
        _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if _base.flock_unsupported(exc, entry.parent):
            _lockless_dirs.add(str(entry.parent))
            return -1
        return None
    _base.flock_noted(fd)
    return fd


def _release(fd: int | None) -> None:
    if fd is None or fd < 0:
        return
    try:
        _base.flock_released(fd)
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _mkdir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)


def _ensure_dir(directory: Path, make_dir: MakeDir | None) -> None:
    """*make_dir(directory)*, skipped for the default ``mkdir`` once this
    process saw the directory exist (every entry of a tier shares it); a
    caller's own *make_dir* (a cancellable scope) always runs."""
    if make_dir is not None:
        make_dir(directory)
        return
    key = str(directory)
    if key in _known_dirs and os.path.isdir(key):
        return
    _mkdir(directory)
    _base.check_cache_dir(directory)
    if len(_known_dirs) > 4096:
        _known_dirs.clear()
    _known_dirs.add(key)


_known_dirs: set[str] = set()


def _unlink(path: str | Path) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


# --------------------------------------------------------------------------
# Payload validation (complete FITS, DATASUM).

# Leading bytes of a body CFITSIO can open: a FITS primary header, or a
# whole-file compression wrapper it decompresses (gzip, bzip2, Unix compress,
# pack, pkzip).
FITS_PAYLOAD_MAGIC = (
    b"SIMPLE  =",
    b"\x1f\x8b",
    b"BZh",
    b"\x1f\x9d",
    b"\x1f\x1e",
    b"PK\x03\x04",
)


def looks_like_fits_payload(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            head = handle.read(9)
    except OSError:
        return False
    return any(head.startswith(magic) for magic in FITS_PAYLOAD_MAGIC)


def verify_fits_payload(path: Path, *, framed: bool) -> None:
    """Raise :class:`_FitsStructureError` unless *path* is a complete payload.

    A plain FITS body is always walked (a header-only scan with seeks). A
    compressed body is decompressed and walked only when the transfer had
    no length framing (*framed* false): a gzip/bzip2/pkzip stream that ends
    early fails its end-of-stream / CRC check; Unix ``compress`` and
    ``pack`` carry no such check and are refused as unverifiable.
    """
    with open(path, "rb") as handle:
        head = handle.read(9)
        if head.startswith(b"SIMPLE  ="):
            handle.seek(0)
            _walk_fits_hdus(handle, os.fstat(handle.fileno()).st_size)
            return
    if framed:
        return
    try:
        if head.startswith(b"\x1f\x8b") or head.startswith(b"BZh"):
            opener: Any = gzip.open if head.startswith(b"\x1f\x8b") else bz2.open
            with opener(path, "rb") as stream:
                _walk_fits_hdus(stream, None)
                while stream.read(1 << 20):
                    pass
            return
        if head.startswith(b"PK\x03\x04"):
            with zipfile.ZipFile(path) as archive:
                members = archive.infolist()
                if not members:
                    raise _FitsStructureError("empty zip archive")
                with archive.open(members[0]) as stream:
                    _walk_fits_hdus(stream, None)
                    while stream.read(1 << 20):
                        pass
            return
    except (EOFError, OSError, zlib.error, zipfile.BadZipFile) as exc:
        raise _FitsStructureError(
            f"compressed stream is incomplete or corrupt ({exc})"
        ) from exc
    raise _FitsStructureError(
        "compression format carries no integrity check, so a body without "
        "Content-Length cannot be verified"
    )


def _datasum_value(raw: bytes | None) -> int | None:
    if raw is None:
        return None
    text = raw.split(b"/", 1)[0].strip().strip(b"'").strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _ones_complement_sum(handle: Any, offset: int, length: int) -> int:
    """32-bit ones' complement sum of *length* bytes (zero-padded to 2880)."""
    import numpy as np

    total = 0
    remaining = length
    pos = offset
    step = 64 * 1024 * 1024
    tail = b""
    while remaining > 0:
        handle.seek(pos)
        chunk = handle.read(min(step, remaining))
        if not chunk:
            break
        pos += len(chunk)
        remaining -= len(chunk)
        data = tail + chunk
        cut = len(data) - len(data) % 4
        tail = data[cut:]
        if cut:
            total += int(np.frombuffer(data[:cut], dtype=">u4").sum(dtype=np.uint64))
    if tail:
        total += int.from_bytes(tail.ljust(4, b"\0"), "big")
    while total >> 32:
        total = (total & 0xFFFFFFFF) + (total >> 32)
    return total


def check_datasums(path: Path) -> str:
    """``"ok"`` / ``"absent"`` / ``"not-fits"``; raise IntegrityError on mismatch.

    Every HDU whose header carries a non-blank ``DATASUM`` has its data unit
    (with its fill to the 2880-byte record) summed and compared.
    """
    with open(path, "rb") as handle:
        if not handle.read(9).startswith(b"SIMPLE  ="):
            return "not-fits"
        return _check_datasums_handle(handle, os.fstat(handle.fileno()).st_size)


def _check_datasums_handle(handle: Any, size: int) -> str:
    """:func:`check_datasums` on an open plain-FITS *handle* of *size* bytes."""
    pos = 0
    index = 0
    checked = 0
    while pos < size:
        handle.seek(pos)
        block = handle.read(FITS_BLOCK)
        if index > 0 and not block.startswith(b"XTENSION="):
            break
        cards: dict[str, bytes] = {}
        header_len = 0
        found_end = False
        while block and not found_end:
            for off in range(0, len(block) - FITS_CARD + 1, FITS_CARD):
                card = block[off : off + FITS_CARD]
                key = card[:8].rstrip().decode("ascii", "replace")
                if key == "END":
                    found_end = True
                    break
                if card[8:10] == b"= " and key not in cards:
                    cards[key] = card[10:]
            header_len += FITS_BLOCK
            if not found_end:
                block = handle.read(FITS_BLOCK)
        if not found_end:
            break
        data_size = _hdu_data_size(cards, index == 0)
        padded = data_size + (-data_size % FITS_BLOCK)
        expected = _datasum_value(cards.get("DATASUM"))
        if expected is not None:
            got = _ones_complement_sum(handle, pos + header_len, padded)
            if got != expected:
                raise IntegrityError(
                    errno.EIO,
                    f"HDU {index}: DATASUM mismatch (header {expected}, "
                    f"data sums to {got})",
                )
            checked += 1
        pos += header_len + padded
        index += 1
    return "ok" if checked else "absent"


# Entries already checked by entry_is_complete, keyed by path with the
# (size, mtime_ns) they had then, so the header walk runs once.
_verified: dict[str, tuple[int, int]] = {}
_verified_lock = threading.Lock()


# Entries are only ever created, replaced (rename) or removed -- never
# rewritten in place -- so while a tier directory's own (inode, mtime) is
# unchanged, no entry in it changed either. Warm epochs check that once per
# directory and second instead of stat-ing every file.
_DIR_RECHECK_S = 1.0
_dir_sigs: dict[str, tuple[tuple[int, int] | None, float]] = {}
# Entry -> the directory signature under which it was last found unchanged.
_quiet_since: dict[str, tuple[int, int]] = {}


def _dir_sig(directory: str) -> tuple[int, int] | None:
    """``(st_ino, st_mtime_ns)`` of *directory*, re-read at most once a second."""
    now = time.monotonic()
    hit = _dir_sigs.get(directory)
    if hit is not None and now - hit[1] < _DIR_RECHECK_S:
        return hit[0]
    try:
        st = os.stat(directory)
        sig: tuple[int, int] | None = (st.st_ino, st.st_mtime_ns)
    except OSError:
        sig = None
    if len(_dir_sigs) > 1024:
        _dir_sigs.clear()
    _dir_sigs[directory] = (sig, now)
    return sig


def is_verified(dest: Path | str) -> bool:
    """*dest* was proven complete by this process and is unchanged since
    (same size and mtime): one ``stat``, no read."""
    key = os.fspath(dest)
    stamp = _verified.get(key)
    if stamp is None:
        return False
    try:
        st = os.stat(key)
    except OSError:
        return False
    return stamp == (st.st_size, st.st_mtime_ns)


def probably_cached(dest: Path | str) -> bool:
    """Cheap hint that *dest* is a complete entry, for look-ahead prefetch
    (a wrong answer only costs a missed prefetch): an entry this process
    verified, with no ``stat`` while its directory has not changed (see
    :func:`_dir_sig`), else a ``stat`` of the file."""
    key = os.fspath(dest)
    stamp = _verified.get(key)
    if stamp is not None:
        sig = _dir_sig(os.path.dirname(key))
        if sig is not None and _quiet_since.get(key) == sig:
            return True
        if is_verified(key):
            if sig is not None:
                if len(_quiet_since) > 65536:
                    _quiet_since.clear()
                _quiet_since[key] = sig
            return True
    return os.path.isfile(key)


def forget_verified(dest: Path | str) -> None:
    """Drop *dest* from this process's verified entries (it vanished)."""
    key = os.fspath(dest)
    with _verified_lock:
        _verified.pop(key, None)
        _quiet_since.pop(key, None)
    _dir_sigs.pop(os.path.dirname(key), None)


def entry_is_complete(dest: Path) -> bool:
    """Cheap re-check of an existing entry (plain FITS header walk).

    Compressed entries are only checked for their magic: decompressing on
    every resolve would cost a full read of the file.
    """
    try:
        stat = dest.stat()
    except OSError:
        return False
    stamp = (stat.st_size, stat.st_mtime_ns)
    key = str(dest)
    with _verified_lock:
        if _verified.get(key) == stamp:
            return True
    if not looks_like_fits_payload(dest):
        return False
    try:
        verify_fits_payload(dest, framed=True)
    except _FitsStructureError as exc:
        _log.warning("cached copy %s is incomplete: %s", dest, exc)
        return False
    except OSError:
        return False
    with _verified_lock:
        _verified[key] = stamp
    return True


# --------------------------------------------------------------------------
# Sidecars and the LRU clock.


def read_sidecar(entry: Path) -> dict[str, Any]:
    """*entry*'s metadata: its own sidecar, else the batch manifest of the
    ``stage()`` call that wrote it (see :func:`write_batch_manifest`)."""
    try:
        with open(sidecar_path(entry), "rb") as handle:
            data = json.loads(handle.read())
    except FileNotFoundError:
        pending = _batch_pending.get(str(entry))
        if pending is not None:
            return dict(pending)
        return dict(_batch_index(str(entry.parent)).get(entry.name, {}))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# --------------------------------------------------------------------------
# Batch manifests: one metadata file for many entries staged together.
#
# stage() of many small files writes no per-entry lock file or sidecar: one
# ``.batch-<token>.json`` holds the metadata of every entry the call
# promoted, and ``.batches.json`` lists a directory's manifests, so reading
# metadata in a directory without batches costs one stat. A per-entry
# sidecar always wins: any later update of a batched entry (pinning, a
# verification mark) writes one, starting from the batched metadata.

BATCH_LIST = ".batches.json"
BATCH_PREFIX = ".batch-"
_batch_memo: dict[str, tuple[Any, dict[str, dict[str, Any]]]] = {}
# Entries ensure_batch promoted whose manifest is not written yet: this
# process already serves their metadata (stage(decode=) reads it at once).
_batch_pending: dict[str, dict[str, Any]] = {}
_batch_lock = threading.Lock()


def _batch_index(directory: str) -> dict[str, dict[str, Any]]:
    """``{entry name: metadata}`` of *directory*'s batch manifests
    (memoized by the manifest list's stamp; later manifests win)."""
    try:
        st = os.stat(os.path.join(directory, BATCH_LIST))
    except OSError:
        return {}
    stamp = (st.st_ino, st.st_size, st.st_mtime_ns)
    hit = _batch_memo.get(directory)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    index: dict[str, dict[str, Any]] = {}
    for name in _read_json_list(os.path.join(directory, BATCH_LIST)):
        if not (isinstance(name, str) and name.startswith(BATCH_PREFIX)):
            continue
        try:
            with open(os.path.join(directory, name), "rb") as handle:
                doc = json.loads(handle.read())
        except (OSError, ValueError):
            continue
        entries = doc.get("entries") if isinstance(doc, dict) else None
        if isinstance(entries, dict):
            index.update((k, v) for k, v in entries.items() if isinstance(v, dict))
    with _batch_lock:
        if len(_batch_memo) > 256:
            _batch_memo.clear()
        _batch_memo[directory] = (stamp, index)
    return index


def _read_json_list(path: str) -> list[Any]:
    try:
        with open(path, "rb") as handle:
            data = json.loads(handle.read())
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _write_json_atomic(path: str, data: Any) -> None:
    tmp = f"{path}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _base.O_NOFOLLOW | _base.O_CLOEXEC
    fd = _posix.open(tmp, flags, 0o644)
    try:
        os.write(fd, json.dumps(data, sort_keys=True).encode())
    finally:
        os.close(fd)
    try:
        os.replace(tmp, path)
    except OSError:
        _unlink(tmp)
        raise


def write_batch_manifest(directory: Path, entries: dict[str, dict[str, Any]]) -> None:
    """Record *entries* (``{entry name: metadata}``) in one batch manifest of
    *directory* and list it in the directory's ``.batches.json``.

    The list is rewritten under a directory lock (two stagers into one
    directory each keep their manifest); a directory whose filesystem has no
    ``flock`` gets per-entry sidecars instead.
    """
    if not entries:
        return
    name = f"{BATCH_PREFIX}{secrets.token_hex(8)}.json"
    try:
        _write_json_atomic(
            str(directory / name),
            {"format": "torchfits-cache-batch", "version": 1, "entries": entries},
        )
        listing = str(directory / BATCH_LIST)
        fd = _try_dir_lock(directory)
        if fd is None:
            raise OSError("no directory lock")
        try:
            names = [n for n in _read_json_list(listing) if isinstance(n, str)]
            # Drop manifests whose entries are all gone (pruned or evicted).
            names = [n for n in names if _batch_alive(directory, n)]
            _write_json_atomic(listing, [*names, name])
        finally:
            _release(fd)
    except OSError as exc:
        _log.debug("batch manifest in %s failed (%s); writing sidecars", directory, exc)
        _unlink(str(directory / name))
        for entry_name, meta in entries.items():
            write_sidecar(directory / entry_name, meta)
        return
    with _batch_lock:
        _batch_memo.pop(str(directory), None)


def batch_is_live(directory: Path, name: str) -> bool:
    """*name* (a batch manifest) still describes an entry that exists."""
    try:
        with open(directory / name, "rb") as handle:
            doc = json.loads(handle.read())
    except (OSError, ValueError):
        return False
    entries = doc.get("entries") if isinstance(doc, dict) else None
    return isinstance(entries, dict) and any(
        (directory / entry).is_file() for entry in entries
    )


def _batch_alive(directory: Path, name: str) -> bool:
    """:func:`batch_is_live`, removing the manifest when it is not."""
    if batch_is_live(directory, name):
        return True
    _unlink(str(directory / name))
    return False


def _try_dir_lock(directory: Path) -> int | None:
    """A blocking ``flock`` on *directory*'s batch list lock, or ``None``."""
    if _fcntl is None or str(directory) in _lockless_dirs:
        return None
    path = str(directory / f"{BATCH_LIST}.lock")
    try:
        fd = _posix.open(path, _LOCK_FLAGS, 0o644)
    except OSError:
        return None
    try:
        # Waits at most TORCHFITS_LOCK_TIMEOUT, like every entry lock.
        locked = _base.flock_exclusive(_fcntl, fd, path)
    except BaseException:
        os.close(fd)
        raise
    if not locked:  # no flock on this filesystem
        os.close(fd)
        return None
    return fd


# The sidecar this thread last wrote for a fetched entry (fresh_sidecar).
_fresh = threading.local()


def fresh_sidecar(entry: Path) -> dict[str, Any] | None:
    """The sidecar this thread just wrote for *entry* when it fetched it, so
    a caller recording the fetch need not read it back; else ``None``."""
    last = getattr(_fresh, "entry", None)
    _fresh.entry = None
    if last is not None and last[0] == str(entry):
        return dict(last[1])
    batch = getattr(_fresh, "batch", None)
    if batch:
        meta = batch.pop(str(entry), None)
        if meta is not None:
            return dict(meta)
    return None


def write_sidecar(entry: Path, data: dict[str, Any], *, fresh: bool = False) -> None:
    """Write *entry*'s sidecar atomically (temporary file and rename).

    *fresh*: the entry was just promoted under its lock and has no sidecar
    yet, so it is written in place -- a reader racing the write sees no
    sidecar or an unparsable one, both read as "no metadata", exactly as
    before it existed -- saving a rename per fetched file.
    """
    target = str(sidecar_path(entry))
    body = json.dumps(data, sort_keys=True).encode()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _base.O_NOFOLLOW | _base.O_CLOEXEC
    if fresh:
        # In place only when nothing is there yet: never truncate (or follow)
        # a file planted at the sidecar's name in a shared directory.
        try:
            fd = _posix.open(target, flags, 0o644)
        except FileExistsError:
            fresh = False
        except OSError as exc:
            _log.debug("could not write cache sidecar for %s: %s", entry, exc)
            return
        else:
            try:
                os.write(fd, body)
            finally:
                os.close(fd)
            return
    tmp = f"{target}.{secrets.token_hex(8)}.tmp"
    try:
        fd = _posix.open(tmp, flags, 0o644)
        try:
            os.write(fd, body)
        finally:
            os.close(fd)
        os.replace(tmp, target)
    except OSError as exc:
        # The sidecar is bookkeeping: an entry without one is still valid.
        _log.debug("could not write cache sidecar for %s: %s", entry, exc)
        _unlink(tmp)


_TOUCH_INTERVAL = 60.0
_touched: dict[str, float] = {}


def touch(entry: Path) -> None:
    """Mark *entry* recently used (sidecar mtime), at most once a minute."""
    now = time.monotonic()
    key = str(entry)
    last = _touched.get(key)
    if last is not None and now - last < _TOUCH_INTERVAL:
        return
    _touched[key] = now
    side = sidecar_path(entry)
    try:
        os.utime(side if side.exists() else entry)
    except OSError:
        pass


@dataclass
class EntryInfo:
    """One cache entry as ``torchfits cache ls`` shows it."""

    path: Path
    tier: str
    size: int
    last_used: float
    uri: str | None = None
    pinned: bool = False
    version: SourceVersion | None = None
    fetched: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def list_entries(tier: Tier) -> list[EntryInfo]:
    out: list[EntryInfo] = []
    try:
        scan = list(os.scandir(tier.root))
    except OSError:
        return out
    for item in scan:
        if not is_entry_name(item.name):
            continue
        try:
            if not item.is_file(follow_symlinks=False):
                continue
            st = item.stat(follow_symlinks=False)
        except OSError:
            continue
        entry = Path(item.path)
        meta = read_sidecar(entry)
        try:
            last_used = sidecar_path(entry).stat().st_mtime
        except OSError:
            last_used = st.st_mtime
        out.append(
            EntryInfo(
                path=entry,
                tier=tier.kind,
                size=st.st_size,
                last_used=last_used,
                uri=meta.get("uri") if isinstance(meta.get("uri"), str) else None,
                pinned=bool(meta.get("pinned")),
                version=SourceVersion.from_json(meta.get("version")),
                fetched=meta.get("fetched")
                if isinstance(meta.get("fetched"), (int, float))
                else None,
                extra=meta,
            )
        )
    return out


def tier_usage(tier: Tier) -> int:
    """Bytes held by entries and in-flight partials of *tier*."""
    total = 0
    try:
        scan = list(os.scandir(tier.root))
    except OSError:
        return 0
    for item in scan:
        if item.name.startswith(".") or len(item.name) < 33:
            continue
        try:
            if item.is_file(follow_symlinks=False):
                total += item.stat(follow_symlinks=False).st_size
        except OSError:
            pass
    return total


def remove_entry(entry: Path) -> bool:
    """Unlink *entry* and its sidecar if nobody holds its lock."""
    fd = _try_entry_lock(entry)
    if fd is None:
        return False
    try:
        entry.unlink(missing_ok=True)
        sidecar_path(entry).unlink(missing_ok=True)
        with _verified_lock:
            _verified.pop(str(entry), None)
            _quiet_since.pop(str(entry), None)
        return True
    except OSError:
        return False
    finally:
        _release(fd)


def evict(
    tier: Tier,
    *,
    target_bytes: int | None = None,
    free_bytes: int = 0,
    keep: Path | None = None,
) -> list[Path]:
    """Evict least recently used unpinned entries of *tier*.

    Stops once usage is at most *target_bytes* (when given) and at least
    *free_bytes* were released. Pinned entries, *keep*, and entries whose lock
    is held (being fetched) are never removed.
    """
    entries = sorted(list_entries(tier), key=lambda e: e.last_used)
    usage = tier_usage(tier)
    freed = 0
    removed: list[Path] = []
    for info in entries:
        over_budget = target_bytes is not None and usage > target_bytes
        if not over_budget and freed >= free_bytes:
            break
        if info.pinned or (keep is not None and info.path == keep):
            continue
        if remove_entry(info.path):
            count("remote_evictions")
            usage -= info.size
            freed += info.size
            removed.append(info.path)
            _log.info(
                "evicted %s (%d bytes) from %s cache", info.path, info.size, tier.kind
            )
    if target_bytes is not None and usage > target_bytes:
        _log.warning(
            "%s cache at %s holds %d bytes, over its %d-byte budget (pinned or "
            "in-use entries cannot be evicted)",
            tier.kind,
            tier.root,
            usage,
            target_bytes,
        )
    return removed


def enforce_budget(entry: Path) -> None:
    tier = tier_of(entry)
    if tier is None or tier.max_bytes is None:
        return
    if tier_usage(tier) > tier.max_bytes:
        evict(tier, target_bytes=tier.max_bytes, keep=entry)


def set_pinned(entry: Path, pinned: bool) -> None:
    with entry_lock(entry):
        meta = read_sidecar(entry)
        meta["pinned"] = bool(pinned)
        write_sidecar(entry, meta)


# --------------------------------------------------------------------------
# Fetch, validate, promote.


def _cleanup_partial(tmp: Path) -> None:
    tmp.unlink(missing_ok=True)
    Path(str(tmp) + ".meta").unlink(missing_ok=True)


# fetch_with_retries() installs a per-thread hook here that every
# fetch_once() of its attempts reports bytes to (time to first byte),
# whichever transport function the attempt went through.
_first_byte_probe = threading.local()


def _both(first: Progress, second: Progress) -> Progress:
    def report(n: int) -> None:
        first(n)
        second(n)

    return report


def _validate_payload(
    source: Source, tmp: Path, result: FetchResult
) -> tuple[int, Any]:
    """Prove a downloaded body (at *tmp*, or in ``result.payload``) is a
    complete FITS payload; ``(size, datasum status)``. Raises (removing the
    partial) for an error page, a truncated body or a DATASUM mismatch."""
    shown = source.display
    datasum: str | None = None
    payload = result.payload
    try:
        # A small body the source kept in memory is validated from
        # there: the bytes on disk are the ones it just wrote.
        handle: Any = io.BytesIO(payload) if payload is not None else open(tmp, "rb")
    except FileNotFoundError:
        raise OSError(f"{shown}: download produced no file") from None
    with handle:
        head = handle.read(9)
        magic = any(head.startswith(m) for m in FITS_PAYLOAD_MAGIC)
        plain = head.startswith(b"SIMPLE  =")
        if source.require_fits_magic and not magic:
            # A 200 error page (CDN outage, login wall, quota notice) is
            # not a FITS file; caching it would be trusted forever.
            _cleanup_partial(tmp)
            raise OSError(
                f"{shown}: response is not a FITS file (no 'SIMPLE  =' "
                "header or gzip/bzip2 signature); not cached"
            )
        size = (
            len(payload) if payload is not None else os.fstat(handle.fileno()).st_size
        )
        try:
            if plain:
                # One handle for the completeness walk and the DATASUMs.
                handle.seek(0)
                _walk_fits_hdus(handle, size)
            elif magic:
                verify_fits_payload(tmp, framed=result.framed)
        except _FitsStructureError as exc:
            # A truncated body promoted here would be trusted forever and
            # fail every later read (CFITSIO status 108).
            _cleanup_partial(tmp)
            raise OSError(
                f"{shown}: incomplete FITS download ({exc}); not cached"
                + ("" if result.framed else " (server sent no usable Content-Length)")
            ) from exc
        if plain and payload is not None and b"DATASUM" not in payload:
            datasum = "absent"  # no HDU can carry one: nothing to sum
        elif plain and verify_datasum_enabled():
            try:
                datasum = _check_datasums_handle(handle, size)
            except IntegrityError as exc:
                _cleanup_partial(tmp)
                raise IntegrityError(
                    errno.EIO, f"{shown}: {exc.strerror}; not cached"
                ) from None
            except (OSError, ValueError, _FitsStructureError):
                datasum = None
        elif not plain:
            datasum = "not-fits"
    return size, datasum


def fetch_once(
    source: Source,
    dest: Path,
    *,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
    prefetched: FetchResult | None = None,
) -> Path:
    """One attempt: download into the partial, prove it complete, promote.

    The caller holds the entry lock. Raises on any failure without touching
    *dest*. With *prefetched* (a body :meth:`Source.fetch_small` already
    holds in memory) the partial is written from it instead of downloaded.
    """
    hook = getattr(_first_byte_probe, "hook", None)
    if hook is not None:
        progress = hook if progress is None else _both(hook, progress)
    lockless = _lockless(dest)
    if lockless:
        # Elsewhere the caller's entry lock already made the directory.
        _ensure_dir(dest.parent, make_dir)
    tmp = partial_path(dest)
    try:
        if prefetched is not None and prefetched.payload is not None:
            _write_file(tmp, prefetched.payload)
            if progress is not None:
                progress(len(prefetched.payload))
            result = prefetched
        else:
            result = source.download(tmp, check=check, progress=progress)
        size, datasum = _validate_payload(source, tmp, result)
        if check is not None:
            check()
        os.replace(tmp, dest)
        if result.resume_state:
            _unlink(str(tmp) + ".meta")
        meta = {
            "uri": redact_uri(source.cache_key),
            "version": result.version.to_json() if result.version else None,
            "size": size,
            "fetched": time.time(),
            "pinned": False,
            "datasum": datasum,
        }
        write_sidecar(dest, meta, fresh=True)
        _fresh.entry = (str(dest), meta)
        st = os.stat(dest)
        with _verified_lock:
            _verified[str(dest)] = (st.st_size, st.st_mtime_ns)
        return dest
    finally:
        if lockless:
            # Token-named temporaries are unique per attempt and cannot be
            # resumed: never leave them behind on failure (on success they
            # were already promoted/removed, so this is a no-op).
            _cleanup_partial(tmp)


def _write_file(path: Path, data: bytes) -> None:
    fd = _posix.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _base.O_NOFOLLOW | _base.O_CLOEXEC,
        0o644,
    )
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
        if _base.durable():
            os.fsync(fd)
    finally:
        os.close(fd)


@dataclass
class SmallFetch:
    """Outcome of :func:`fetch_small_locked`.

    ``path`` is set when the entry is final (a hit, or a regular transfer
    ran); otherwise ``body`` holds the object and ``held`` its entry lock,
    both for :func:`promote_small`.
    """

    path: Path | None
    fetched: bool
    held: HeldLock | None = None
    body: FetchResult | None = None
    started: float | None = None  # perf_counter() before the body was asked for
    ttfb: float | None = None  # seconds until the body arrived


def fetch_small_locked(
    source: Source,
    dest: Path,
    *,
    limit: int,
    fallback: Callable[[], Path],
    make_dir: MakeDir | None = None,
) -> SmallFetch:
    """Transfer-thread half of a batched fetch of *source* into *dest*.

    A complete entry is a hit. Otherwise, under the entry lock (one fetch
    per node, as for :func:`ensure`), an object of at most *limit* bytes is
    fetched into memory and returned with the lock still held, for the
    caller's promoting thread; anything else -- a larger object, a failed
    small fetch -- runs *fallback* (the regular locked transfer, with
    retries) right here.
    """
    if dest.is_file() and entry_is_complete_for(source, dest):
        touch(dest)
        count("remote_hits")
        return SmallFetch(dest, False)
    held: HeldLock | None = acquire_entry_lock(dest, make_dir)
    try:
        if dest.is_file():
            if entry_is_complete_for(source, dest):
                touch(dest)
                return SmallFetch(dest, False)
            remove_entry_locked(dest)
        if upstream_for(source.cache_key, dest) is not None:
            # A node-local entry fills the shared tier first (one fetch per
            # cluster, see fill()): the regular transfer does that.
            return SmallFetch(fallback(), True)
        require_online(source.display)
        started = time.perf_counter()
        try:
            body = source.fetch_small(limit)
        except Exception as exc:
            source.release()
            if not is_transient(exc):
                # A 404, a blocked address, ...: the regular transfer would
                # only send the same request again and fail the same way.
                count("remote_errors")
                raise
            body = None  # the regular transfer retries and reports it
        if body is not None:
            # The whole small body: its arrival bounds the first byte's.
            out = SmallFetch(
                None, True, held, body, started, time.perf_counter() - started
            )
            held = None
            return out
        return SmallFetch(fallback(), True)
    finally:
        if held is not None:
            held.release()


def promote_small(
    source: Source,
    dest: Path,
    pending: SmallFetch,
    *,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
) -> Path:
    """Promoting-thread half: validate and promote a :func:`fetch_small_locked`
    body like a download (one attempt), then release its entry lock.

    Raises on failure (the caller falls back to a regular transfer).
    """
    try:
        return fetch_with_retries(
            source,
            dest,
            make_dir=make_dir,
            retries=0,
            started=pending.started,
            ttfb=pending.ttfb,
            attempt_fn=lambda target: fetch_once(
                source,
                target,
                make_dir=make_dir,
                progress=progress,
                prefetched=pending.body,
            ),
        )
    finally:
        if pending.held is not None:
            pending.held.release()


def fetch_with_retries(
    source: Source,
    dest: Path,
    *,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
    retries: int | None = None,
    attempt_fn: Callable[[Path], Path] | None = None,
    started: float | None = None,
    ttfb: float | None = None,
) -> Path:
    """:func:`fetch_once` with backoff + jitter on transient failures.

    Dropped connections, timeouts, throttling (429, honouring
    ``Retry-After``) and 5xx are retried ``TORCHFITS_FETCH_RETRIES`` times
    (default 3), resuming from the kept partial where the source allows. A
    full disk evicts least recently used entries of the tier and retries
    once, then raises :class:`CacheFullError`.
    """
    require_online(source.display)
    budget = _base.fetch_retries() if retries is None else retries
    count("remote_misses")
    if started is None:
        started = time.perf_counter()
    # Time to first byte: the first progress report of the attempt's
    # fetch_once (however the attempt reaches it); a small body fetched ahead
    # of the lock brings its own measurement.
    first_byte: list[float] = []

    def on_bytes(n: int) -> None:
        if n and not first_byte:
            first_byte.append(time.perf_counter())

    previous_hook = getattr(_first_byte_probe, "hook", None)
    _first_byte_probe.hook = on_bytes
    try:
        return _fetch_attempts(
            source,
            dest,
            check=check,
            make_dir=make_dir,
            progress=progress,
            attempt_fn=attempt_fn,
            budget=budget,
            started=started,
            ttfb=ttfb,
            first_byte=first_byte,
        )
    finally:
        _first_byte_probe.hook = previous_hook


def _fetch_attempts(
    source: Source,
    dest: Path,
    *,
    check: CancelCheck | None,
    make_dir: MakeDir | None,
    progress: Progress | None,
    attempt_fn: Callable[[Path], Path] | None,
    budget: int,
    started: float,
    ttfb: float | None,
    first_byte: list[float],
) -> Path:
    attempt = 0
    evicted = False
    while True:
        attempt_started = time.perf_counter()
        first_byte.clear()
        try:
            if attempt_fn is not None:
                result = attempt_fn(dest)
            else:
                result = fetch_once(
                    source, dest, check=check, make_dir=make_dir, progress=progress
                )
            seconds = time.perf_counter() - started
            if ttfb is None and first_byte:
                ttfb = first_byte[0] - attempt_started
            try:
                nbytes = result.stat().st_size
            except OSError:
                nbytes = 0
            with _stats_lock:
                _stats["remote_fetches"] += 1
                _stats["remote_fetch_seconds"] += seconds
                _stats["remote_bytes_fetched"] += nbytes
                if ttfb is not None:
                    _stats["remote_ttfb_seconds"] += ttfb
            record_transfer(
                source.cache_key, source.display, nbytes, seconds, ttfb=ttfb
            )
            enforce_budget(result)
            return result
        except Exception as exc:
            if is_disk_full(exc):
                tmp = partial_path(dest)
                partial_size = tmp.stat().st_size if tmp.exists() else 0
                _cleanup_partial(tmp)
                tier = tier_of(dest) or Tier(dest.parent, "dir")
                if not evicted:
                    evicted = True
                    freed = evict(tier, free_bytes=max(partial_size * 2, 1))
                    if freed:
                        _log.warning(
                            "cache disk full at %s: evicted %d entries, retrying",
                            dest.parent,
                            len(freed),
                        )
                        continue
                raise CacheFullError(
                    getattr(exc, "errno", None) or errno.ENOSPC,
                    f"{source.display}: cache disk full at {dest.parent} "
                    "(no evictable entries left); free space, lower the "
                    "working set, or set TORCHFITS_CACHE_MAX_BYTES",
                ) from None
            if not is_transient(exc) or attempt >= budget:
                count("remote_errors")
                raise
            count("remote_retries")
            delay = _base.backoff_delay(attempt, _base.retry_after_of(exc))
            attempt += 1
            _log.warning(
                "transient failure fetching %s (%s); retry %d/%d in %.1fs",
                source.display,
                _base.scrub_secrets(str(exc)),
                attempt,
                budget,
                delay,
            )
            _base.sleep(delay)


def copy_between_tiers(
    upstream: Path,
    dest: Path,
    *,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
) -> Path:
    """Copy a validated *upstream* entry into *dest* (caller holds dest lock)."""
    from torchfits._sources.fs import copy_file

    (make_dir or _mkdir)(dest.parent)
    tmp = partial_path(dest)
    try:
        copy_file(upstream, tmp)
        if tmp.stat().st_size != upstream.stat().st_size:
            raise OSError(f"{upstream}: short copy into {dest.parent}")
        if check is not None:
            check()
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    meta = read_sidecar(upstream)
    meta["pinned"] = False
    write_sidecar(dest, meta)
    enforce_budget(dest)
    return dest


def upstream_for(key: str, dest: Path) -> Path | None:
    """The shared-tier entry backing a local-tier *dest*, if tiers apply."""
    managed = tiers()
    if len(managed) < 2 or not _same_dir(dest.parent, managed[0].root):
        return None
    return entry_path(key, managed[1].root)


def fill(
    source: Source,
    dest: Path,
    *,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
    attempt_fn: Callable[[Path], Path] | None = None,
) -> Path:
    """Make *dest* hold *source* (caller holds *dest*'s lock).

    *attempt_fn(path)* replaces :func:`fetch_once` for one transfer attempt.

    For a local-tier *dest*, the shared tier is consulted first and filled
    (one fetch, under its own lock) before the copy to node-local storage.
    """
    upstream = upstream_for(source.cache_key, dest)
    if upstream is None:
        return fetch_with_retries(
            source,
            dest,
            check=check,
            make_dir=make_dir,
            progress=progress,
            attempt_fn=attempt_fn,
        )
    with entry_lock(upstream):
        if not (upstream.is_file() and entry_is_complete_for(source, upstream)):
            if upstream.is_file():
                remove_entry_locked(upstream)
            fetch_with_retries(
                source,
                upstream,
                check=check,
                progress=progress,
                attempt_fn=attempt_fn,
            )
        else:
            touch(upstream)
    return copy_between_tiers(upstream, dest, check=check, make_dir=make_dir)


def entry_is_complete_for(source: Source, entry: Path) -> bool:
    """A cached *entry* is usable for *source* (complete; current for files)."""
    if source.require_fits_magic or looks_like_fits_payload(entry):
        if not entry_is_complete(entry):
            return False
    from torchfits._sources.fs import FileSource

    if isinstance(source, FileSource):
        # Filesystem versions cost one stat: always revalidate.
        recorded = SourceVersion.from_json(read_sidecar(entry).get("version"))
        try:
            current = source.stat()
        except OSError:
            return recorded is not None  # source gone: keep serving the copy
        return current.matches(recorded)
    return True


def revalidate(source: Source, entry: Path) -> bool:
    """True when *entry* still holds the source's current version."""
    recorded = SourceVersion.from_json(read_sidecar(entry).get("version"))
    if recorded is None:
        return False
    return source.stat().matches(recorded)


def ensure(
    source: Source,
    *,
    cache_dir: Path | None = None,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
    refresh: bool = False,
) -> tuple[Path, bool]:
    """``(local path, fetched)`` for *source*: a cache hit or a locked fetch.

    *cache_dir* names an explicit single directory (no tiers, no budget).
    With *refresh*, a hit is revalidated against the source version first.
    """
    root = cache_dir if cache_dir is not None else tiers()[0].root
    dest = entry_path(source.cache_key, root)
    if not refresh and dest.is_file() and entry_is_complete_for(source, dest):
        touch(dest)
        count("remote_hits")
        return dest, False
    with entry_lock(dest, make_dir):
        if dest.is_file():
            usable = entry_is_complete_for(source, dest)
            if usable and refresh and not offline():
                usable = revalidate(source, dest)
            if usable:
                touch(dest)
                return dest, False
            remove_entry_locked(dest)
        if offline():
            upstream = upstream_for(source.cache_key, dest)
            if upstream is not None and upstream.is_file():
                return copy_between_tiers(upstream, dest, check=check), True
            require_online(source.display)
        if refresh:
            upstream = upstream_for(source.cache_key, dest)
            if upstream is not None and upstream.is_file():
                with entry_lock(upstream):
                    if not revalidate(source, upstream):
                        remove_entry_locked(upstream)
        fill(source, dest, check=check, make_dir=make_dir, progress=progress)
        return dest, True


# A batch writes its manifest (and enforces the tier budget) at least this
# often, so an interrupted or huge batch keeps its metadata and its budget.
BATCH_FLUSH_BYTES = 256 << 20

BatchDone = Callable[[int, Path | None, bool, BaseException | None], None]


def ensure_batch(
    sources: list[Source],
    root: Path,
    *,
    pin: bool = False,
    progress: Progress | None = None,
    done: BatchDone | None = None,
) -> list[tuple[Path | None, bool, BaseException | None]]:
    """:func:`ensure` for many small filesystem files staged together.

    The per-entry protocol costs a lock file, a flock and a sidecar per
    entry, which dominates copying a small file. Here each file is copied to
    a per-attempt temporary name, validated like any download and renamed
    into place (so a concurrent fetcher of the same entry can never share or
    corrupt a partial: at worst both copy it), and the metadata of the
    promoted entries goes into batch manifests, written every
    :data:`BATCH_FLUSH_BYTES` and at the end. A full disk hands that source
    to the locked per-entry protocol (evict, retry, :class:`CacheFullError`).

    ``done(index, path, fetched, error)`` is called as each source finishes,
    in order; it may raise to stop the batch (what was promoted keeps its
    metadata). Returns ``(path, fetched, error)`` per source finished.
    """
    root.mkdir(parents=True, exist_ok=True)
    out: list[tuple[Path | None, bool, BaseException | None]] = []
    pending: dict[str, dict[str, Any]] = {}
    pending_bytes = 0
    tier: Tier | None = None
    # fresh_sidecar() hands each fetched entry's metadata back to the caller.
    fresh: dict[str, dict[str, Any]] = {}
    _fresh.batch = fresh

    def flush() -> None:
        nonlocal pending_bytes
        try:
            write_batch_manifest(root, dict(pending))
        finally:
            for name in pending:
                _batch_pending.pop(str(root / name), None)
            pending.clear()
            pending_bytes = 0
        # After the manifest: eviction must see this batch's pinned flags.
        if tier is not None and tier.max_bytes is not None:
            if tier_usage(tier) > tier.max_bytes:
                evict(tier, target_bytes=tier.max_bytes)

    try:
        for index, source in enumerate(sources):
            dest = entry_path(source.cache_key, root)
            if tier is None:
                tier = tier_of(dest)
            path: Path | None = None
            fetched = False
            error: BaseException | None = None
            try:
                path, fetched, meta = _batch_one(source, dest, pin, progress)
                if meta is not None:
                    pending[dest.name] = meta
                    fresh[str(dest)] = meta
                    _batch_pending[str(dest)] = meta
                    pending_bytes += meta["size"]
            except Exception as exc:  # collected; the caller raises later
                error = exc
            out.append((path, fetched, error))
            if pending_bytes >= BATCH_FLUSH_BYTES:
                flush()
            if done is not None:
                done(index, path, fetched, error)
    finally:
        # Even when interrupted: entries already promoted keep their metadata.
        flush()
    return out


def _batch_one(
    source: Source, dest: Path, pin: bool, progress: Progress | None
) -> tuple[Path, bool, dict[str, Any] | None]:
    """One source of :func:`ensure_batch`: ``(path, fetched, metadata to
    record)``; the metadata is ``None`` for a hit or a locked fetch."""
    if dest.is_file() and entry_is_complete_for(source, dest):
        count("remote_hits")
        if pin and not read_sidecar(dest).get("pinned"):
            set_pinned(dest, True)
        return dest, False, None
    count("remote_misses")
    started = time.perf_counter()
    tmp = dest.with_name(f"{dest.name}.{secrets.token_hex(6)}.partial")
    try:
        try:
            result = source.download(tmp, progress=progress)
            size, datasum = _validate_payload(source, tmp, result)
        except Exception as exc:
            if not is_disk_full(exc):
                raise
            _cleanup_partial(tmp)
            with entry_lock(dest):
                fetch_with_retries(source, dest, progress=progress)
            return dest, True, None
        os.replace(tmp, dest)
    finally:
        _cleanup_partial(tmp)
    # A sidecar left by an earlier per-entry fetch or pin would outrank the
    # manifest and describe the bytes just replaced.
    sidecar_path(dest).unlink(missing_ok=True)
    seconds = time.perf_counter() - started
    st = os.stat(dest)
    with _verified_lock:
        _verified[str(dest)] = (st.st_size, st.st_mtime_ns)
    with _stats_lock:
        _stats["remote_fetches"] += 1
        _stats["remote_fetch_seconds"] += seconds
        _stats["remote_bytes_fetched"] += size
    record_transfer(source.cache_key, source.display, size, seconds)
    return (
        dest,
        True,
        {
            "uri": redact_uri(source.cache_key),
            "version": result.version.to_json() if result.version else None,
            "size": size,
            "fetched": time.time(),
            "pinned": bool(pin),
            "datasum": datasum,
        },
    )


def remove_entry_locked(entry: Path) -> None:
    """Drop *entry* (the caller holds its lock)."""
    entry.unlink(missing_ok=True)
    sidecar_path(entry).unlink(missing_ok=True)
    with _verified_lock:
        _verified.pop(str(entry), None)
        _quiet_since.pop(str(entry), None)


def find_cached(key: str) -> Path | None:
    """The fastest tier's complete entry for *key*, if any."""
    for tier in tiers():
        entry = entry_path(key, tier.root)
        if entry.is_file():
            return entry
    return None


def match_entries(
    entries: list[EntryInfo], patterns: list[str] | None
) -> list[EntryInfo]:
    """Entries whose URI or file name matches any glob in *patterns*."""
    if not patterns:
        return entries
    out = []
    for info in entries:
        for pat in patterns:
            if fnmatch.fnmatchcase(info.uri or "", pat) or fnmatch.fnmatchcase(
                info.path.name, pat
            ):
                out.append(info)
                break
    return out
