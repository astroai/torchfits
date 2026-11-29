"""Stage a working set of FITS files to fast local storage (RC-6).

:func:`stage` fetches remote URLs (HTTP(S), VOSpace, ``s3://``, ``gs://``,
``az://``) and copies shared-filesystem paths into the torchfits cache -- the
node-local tier when one is detected (``$SLURM_TMPDIR``, CANFAR ``/scratch``,
``TORCHFITS_LOCAL_CACHE``), else the shared cache -- or into an explicit
directory, in parallel, before training starts. Each transfer is the cache's
own: one fetch per node under a file lock, retried on transient failures,
proven complete (and ``DATASUM``-checked) before it becomes visible.

Torch-free: ``torchfits cache stage`` uses it from the shell.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

__all__ = ["StageProgress", "StageResult", "stage"]


@dataclass(frozen=True)
class StageProgress:
    """One finished source, as passed to ``stage(progress=...)``."""

    done: int
    """Sources finished so far (including this one)."""
    total: int
    """Distinct sources in the call."""
    source: str
    """The source, with any credentials redacted."""
    path: str | None
    """Its local path, or ``None`` when it failed."""
    fetched: bool
    """``True`` when this call transferred it, ``False`` on a cache hit."""
    bytes_done: int
    """Bytes transferred by this call so far."""
    error: BaseException | None = None


class StageResult(list[str]):
    """Local paths of a :func:`stage` call, in source order (a ``list``).

    ``mapping`` maps each staged source to its local path; ``fetched`` lists
    the sources this call transferred, ``bytes_fetched`` their size,
    ``seconds`` the wall time and ``manifest`` the manifest path. With
    ``stage(decode=...)``, ``decoded`` maps each source to its decoded cache
    entry. Use it as a context manager (or call :meth:`cleanup`) to remove
    what this call fetched or derived when ``stage(..., cleanup=True)``.
    """

    def __init__(
        self,
        mapping: dict[str, str],
        *,
        root: str,
        fetched: list[str],
        bytes_fetched: int,
        seconds: float,
        manifest: str | None,
        cleanup: bool,
        created: list[str],
        decoded: dict[str, str] | None = None,
    ) -> None:
        super().__init__(mapping.values())
        self.decoded = decoded or {}
        self.mapping = mapping
        self.root = root
        self.fetched = fetched
        self.bytes_fetched = bytes_fetched
        self.seconds = seconds
        self.manifest = manifest
        self._cleanup = cleanup
        self._created = created

    @property
    def paths(self) -> list[str]:
        return list(self)

    def cleanup(self) -> None:
        """Remove the files this call fetched (cache hits are left alone)."""
        from torchfits import _cache_store as store

        for path in self._created:
            store.remove_entry(Path(path))
        self._created.clear()

    def __enter__(self) -> "StageResult":
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._cleanup:
            self.cleanup()


def _expand_directories(items: list[str]) -> list[str]:
    """A filesystem directory stands for every regular file under it."""
    from torchfits._sources import is_fetchable_url

    out: list[str] = []
    for item in items:
        if not is_fetchable_url(item):
            path = Path(item.removeprefix("file://")).expanduser()
            if path.is_dir():
                out.extend(
                    str(p)
                    for p in sorted(path.rglob("*"))
                    if p.is_file() and not p.is_symlink()
                )
                continue
        out.append(item)
    return out


def _local_rank() -> int:
    for name in ("LOCAL_RANK", "SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK"):
        raw = os.environ.get(name, "")
        if raw.isdigit():
            return int(raw)
    return 0


def _rotate_for_rank(items: list[str]) -> list[str]:
    """Each local rank starts at a different offset, so ranks staging the
    same list on one node fetch different files first instead of queueing
    behind one lock."""
    rank = _local_rank()
    if rank == 0 or len(items) < 2:
        return items
    local_world = 0
    for name in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
        raw = os.environ.get(name, "").split("(")[0]
        if raw.isdigit():
            local_world = int(raw)
            break
    step = len(items) // max(local_world, rank + 1)
    offset = (rank * max(step, 1)) % len(items)
    return items[offset:] + items[:offset]


def stage(
    sources: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    to: str | os.PathLike[str] | None = None,
    *,
    workers: int = 32,
    pin: bool = False,
    refresh: bool = False,
    manifest: str | os.PathLike[str] | bool | None = None,
    progress: Callable[[StageProgress], None] | None = None,
    cleanup: bool = False,
    decode: bool | str = False,
) -> StageResult:
    """Fetch or copy *sources* to local storage; return their local paths.

    Parameters
    ----------
    sources
        URLs (``http(s)://``, ``vos:``/``vault:``, ``s3://``, ``gs://``,
        ``az://``) or filesystem paths (``$PROJECT``, Lustre, GPFS, CephFS,
        CANFAR ``/arc``); one or an iterable. A directory stands for every
        file under it. Duplicates are staged once.
    to
        Directory to stage into. ``None`` uses the torchfits cache: the
        node-local tier when one is detected, else the shared cache. Remote
        datasets and ``resolve`` calls then hit the staged copies; with
        ``to=``, pass the same directory as the dataset's ``cache_dir``.
    workers
        Concurrent remote transfers (large objects are additionally split
        into parallel streams). Small remote files are latency-bound, so the
        default keeps many requests in flight. Filesystem copies run one at a
        time next to them (large files as parallel in-kernel streams).
    pin
        Pin the staged entries so the cache budget never evicts them.
    refresh
        Revalidate cache hits against the source version (one metadata
        request each) and fetch changed sources again. Filesystem sources
        are always revalidated.
    manifest
        Write a JSON manifest (sources with credentials redacted, local path,
        size, version, whether fetched) to this path; ``True`` writes
        ``torchfits-manifest.json`` in the staging directory.
    progress
        Called with a :class:`StageProgress` after each source finishes.
    cleanup
        Remove the files this call fetched when the result's ``with`` block
        exits, or at interpreter exit (the end of a batch job) otherwise.
        Cache hits that were already present are never removed.
    decode
        Also derive a decoded cache entry from each staged file, so warm reads
        do no decompression or byte swapping: ``"fits"`` (an uncompressed
        FITS copy any tool reads) or ``"blocks"`` (native-endian,
        page-aligned arrays for datasets built with
        ``cache_layout="blocks"``). ``False`` (default) stages raw files only.
        Decoded entries sit beside the raw ones, are pinned with them, and
        are listed in ``result.decoded``.

    Raises
    ------
    OSError
        After every transfer has finished, when any source failed: the first
        failure, with a note counting the others and ``failures`` mapping each
        failed source to its exception. Successful transfers stay cached.
    """
    from torchfits._decoded import check_layout

    if decode is True:
        raise ValueError("decode must be 'fits', 'blocks' or False; got True")
    layout = check_layout(decode)
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    from torchfits import _cache_store as store
    from torchfits._sources import open_source, redact_uri

    if isinstance(sources, (str, os.PathLike)):
        items = [os.fspath(sources)]
    else:
        items = [os.fspath(s) for s in sources]
    unique = list(dict.fromkeys(_expand_directories(items)))
    root = Path(to).expanduser() if to is not None else None
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
    target_root = root if root is not None else store.tiers()[0].root

    lock = threading.Lock()
    results: dict[str, str] = {}
    failures: dict[str, BaseException] = {}
    records: dict[str, dict[str, Any]] = {}
    fetched_sources: list[str] = []
    created: list[str] = []
    decoded: dict[str, str] = {}
    counters = {"done": 0, "bytes": 0}
    started = time.perf_counter()

    def add_bytes(n: int) -> None:
        with lock:
            counters["bytes"] += n

    def one(item: str) -> None:
        shown = redact_uri(item)
        path: Path | None = None
        fetched = False
        error: BaseException | None = None
        derived_path: Path | None = None
        derived = False
        try:
            source = open_source(item)
            path, fetched = store.ensure(
                source, cache_dir=root, refresh=refresh, progress=add_bytes
            )
            if pin:
                store.set_pinned(path, True)
            else:
                store.touch(path)
            meta = store.read_sidecar(path)
            record = {
                "source": shown,
                "path": str(path),
                "size": path.stat().st_size,
                "version": meta.get("version"),
                "datasum": meta.get("datasum"),
                "fetched": fetched,
                "pinned": bool(meta.get("pinned")),
            }
            if layout is not None:
                from torchfits import _decoded

                derived_path, derived = _decoded.ensure_derived(
                    _decoded.origin_of(str(path)), layout, pin=pin
                )
                record["decoded"] = str(derived_path)
                record["layout"] = layout
        except Exception as exc:  # collected; raised after all transfers
            error = exc
        with lock:
            counters["done"] += 1
            if error is not None:
                failures[item] = error
            else:
                assert path is not None
                results[item] = str(path)
                records[item] = record
                if fetched:
                    fetched_sources.append(item)
                    created.append(str(path))
                if derived_path is not None:
                    decoded[item] = str(derived_path)
                    if derived:
                        created.append(str(derived_path))
            event = StageProgress(
                done=counters["done"],
                total=len(unique),
                source=shown,
                path=None if path is None else str(path),
                fetched=fetched,
                bytes_done=counters["bytes"],
                error=error,
            )
        if progress is not None:
            progress(event)

    from torchfits._sources import is_fetchable_url

    order = _rotate_for_rank(unique)
    # Remote transfers wait on the network: many in flight. Filesystem copies
    # are syscall-bound Python, where threads only contend for the GIL, so
    # they run one after another (a large file is still copied as parallel
    # in-kernel streams) -- alongside the remote pool.
    remote_items = [i for i in order if is_fetchable_url(i)]
    local_items = [i for i in order if not is_fetchable_url(i)]
    pool_size = min(workers, len(remote_items))
    if pool_size <= 1:
        for item in remote_items + local_items:
            one(item)
    else:
        with ThreadPoolExecutor(
            pool_size, thread_name_prefix="torchfits-stage"
        ) as pool:
            futures = [pool.submit(one, item) for item in remote_items]
            for item in local_items:
                one(item)
            for future in futures:
                future.result()

    manifest_path: str | None = None
    if manifest:
        manifest_path = (
            str(target_root / "torchfits-manifest.json")
            if manifest is True
            else os.fspath(manifest)
        )
        _write_manifest(
            Path(manifest_path),
            target_root,
            [records[i] for i in unique if i in records],
            [redact_uri(i) for i in unique if i in failures],
        )

    result = StageResult(
        {item: results[item] for item in unique if item in results},
        root=str(target_root),
        fetched=fetched_sources,
        bytes_fetched=counters["bytes"],
        seconds=time.perf_counter() - started,
        manifest=manifest_path,
        cleanup=cleanup,
        created=created,
        decoded={item: decoded[item] for item in unique if item in decoded},
    )
    if cleanup and created:
        atexit.register(result.cleanup)
    if failures:
        first_source, first = next(iter(failures.items()))
        if len(failures) > 1:
            first.add_note(
                f"{len(failures)} of {len(unique)} sources failed to stage "
                f"(first shown: {redact_uri(first_source)})"
            )
        try:
            first.failures = {  # type: ignore[attr-defined]
                redact_uri(k): v for k, v in failures.items()
            }
            first.stage_result = result  # type: ignore[attr-defined]
        except AttributeError:
            pass
        raise first
    return result


def _write_manifest(
    path: Path, root: Path, entries: list[dict[str, Any]], failed: list[str]
) -> None:
    doc = {
        "format": "torchfits-stage-manifest",
        "version": 1,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(root),
        "entries": entries,
        "failed": failed,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True))
    os.replace(tmp, path)
