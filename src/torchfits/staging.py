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
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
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


@dataclass
class StageResult(Mapping[str, str]):
    """Local paths of a :func:`stage` call: a mapping ``source -> local path``.

    Iterating yields the sources in the order given; ``paths`` lists the local
    paths in that order. Use it as a context manager (or call
    :meth:`cleanup`) to remove what this call fetched when
    ``stage(..., cleanup=True)``.
    """

    mapping: dict[str, str]
    root: str
    fetched: list[str] = field(default_factory=list)
    bytes_fetched: int = 0
    seconds: float = 0.0
    manifest: str | None = None
    _cleanup: bool = False
    _created: list[str] = field(default_factory=list, repr=False)

    def __getitem__(self, source: str) -> str:
        return self.mapping[source]

    def __iter__(self) -> Iterator[str]:
        return iter(self.mapping)

    def __len__(self) -> int:
        return len(self.mapping)

    @property
    def paths(self) -> list[str]:
        return list(self.mapping.values())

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
    workers: int = 8,
    pin: bool = False,
    refresh: bool = False,
    manifest: str | os.PathLike[str] | bool | None = None,
    progress: Callable[[StageProgress], None] | None = None,
    cleanup: bool = False,
    decode: bool | str = False,
) -> StageResult:
    """Fetch or copy *sources* to local storage; return ``source -> local path``.

    Parameters
    ----------
    sources
        URLs (``http(s)://``, ``vos:``/``vault:``, ``s3://``, ``gs://``,
        ``az://``) or filesystem paths (``$PROJECT``, Lustre, GPFS, CephFS,
        CANFAR ``/arc``); one or an iterable. Duplicates are staged once.
    to
        Directory to stage into. ``None`` uses the torchfits cache: the
        node-local tier when one is detected, else the shared cache. Remote
        datasets and ``resolve`` calls then hit the staged copies; with
        ``to=``, pass the same directory as the dataset's ``cache_dir``.
    workers
        Concurrent transfers (large single files are additionally split into
        parallel streams).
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
        Reserved for decoded cache layouts; only ``False`` is supported.

    Raises
    ------
    OSError
        After every transfer has finished, when any source failed: the first
        failure, with a note counting the others and ``failures`` mapping each
        failed source to its exception. Successful transfers stay cached.
    """
    if decode:
        raise NotImplementedError(
            "stage(decode=...) is reserved for decoded cache layouts, which "
            "this release does not provide; stage raw files with decode=False"
        )
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    from torchfits import _cache_store as store
    from torchfits._sources import open_source, redact_uri

    if isinstance(sources, (str, os.PathLike)):
        items = [os.fspath(sources)]
    else:
        items = [os.fspath(s) for s in sources]
    unique = list(dict.fromkeys(items))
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

    order = _rotate_for_rank(unique)
    if workers == 1 or len(order) == 1:
        for item in order:
            one(item)
    else:
        with ThreadPoolExecutor(
            min(workers, len(order)), thread_name_prefix="torchfits-stage"
        ) as pool:
            list(pool.map(one, order))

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
        mapping={item: results[item] for item in unique if item in results},
        root=str(target_root),
        fetched=fetched_sources,
        bytes_fetched=counters["bytes"],
        seconds=time.perf_counter() - started,
        manifest=manifest_path,
        _cleanup=cleanup,
        _created=created,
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
