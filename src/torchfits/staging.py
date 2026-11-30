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
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable

from ._progress import StageProgress

__all__ = ["StageProgress", "StageResult", "stage"]

#: Remote objects up to this size are fetched into memory by the transfer
#: pool and promoted by the calling thread (see :func:`stage`).
SMALL_OBJECT_BYTES = 1024 * 1024
#: Filesystem files at least this large are copied side by side, up to
#: LOCAL_STREAMS at a time; smaller ones one after another.
LOCAL_PARALLEL_BYTES = 4 * 1024 * 1024
LOCAL_STREAMS = 4


def _file_size(item: str) -> int:
    try:
        return os.stat(Path(item.removeprefix("file://")).expanduser()).st_size
    except OSError:
        return 0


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
        default keeps many requests in flight; one of 1 MiB or less is
        fetched into memory under its entry lock and promoted by the calling
        thread, which does the filesystem bookkeeping of every small file.
        Filesystem copies of 4 MiB or more run up to four side by side, the
        smaller ones one after another (a very large file as parallel
        in-kernel streams).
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
        Called with a :class:`StageProgress` (a :class:`torchfits.Progress`
        with ``unit="sources"``) after each source finishes.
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

    def finish(
        item: str, path: Path | None, fetched: bool, error: BaseException | None
    ) -> None:
        shown = redact_uri(item)
        record: dict[str, Any] = {}
        derived_path: Path | None = None
        derived = False
        if error is None:
            assert path is not None
            try:
                fresh = store.fresh_sidecar(path) if fetched else None
                if pin:
                    if not (fresh or store.read_sidecar(path)).get("pinned"):
                        store.set_pinned(path, True)
                        fresh = None  # the sidecar just changed
                elif not fetched:
                    store.touch(path)  # a fresh entry's sidecar is already new
                meta = fresh if fresh is not None else store.read_sidecar(path)
                size = meta.get("size")
                record = {
                    "source": shown,
                    "path": str(path),
                    "size": size if isinstance(size, int) else path.stat().st_size,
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
                unit="sources",
                source=shown,
                path="" if error is not None or path is None else str(path),
                fetched=fetched,
                bytes_done=counters["bytes"],
                error=error,
            )
        if progress is not None:
            progress(event)

    def one(item: str, source: Any = None) -> None:
        """The regular transfer: lock, fetch (with retries), promote."""
        path: Path | None = None
        fetched = False
        error: BaseException | None = None
        try:
            if source is None:
                source = open_source(item)
            path, fetched = store.ensure(
                source, cache_dir=root, refresh=refresh, progress=add_bytes
            )
        except Exception as exc:  # collected; raised after all transfers
            error = exc
        finally:
            if source is not None:
                source.release()
        finish(item, path, fetched, error)

    def fetch_ahead(item: str) -> tuple[Any, Any]:
        """Transfer thread: a hit, a regular transfer, or a small body to
        promote on the calling thread (lock held), or the error."""
        source: Any = None
        try:
            source = open_source(item)
            dest = store.entry_path(source.cache_key, fast_root)
            return source, store.fetch_small_locked(
                source,
                dest,
                limit=SMALL_OBJECT_BYTES,
                fallback=lambda: store.fill(source, dest, progress=add_bytes),
            )
        except Exception as exc:  # collected; raised after all transfers
            return source, exc
        finally:
            if source is not None:
                source.release()

    from torchfits._sources import is_fetchable_url

    order = _rotate_for_rank(unique)
    # Remote transfers wait on the network: many in flight. Filesystem copies
    # are syscall-bound Python, where threads only contend for the GIL, so
    # they run one after another (a large file is still copied as parallel
    # in-kernel streams) -- alongside the remote pool.
    remote_items = [i for i in order if is_fetchable_url(i)]
    local_items = [i for i in order if not is_fetchable_url(i)]
    # Large filesystem files are in-kernel copies that release the
    # interpreter: a few run side by side; small ones stay on this thread.
    large_local = [i for i in local_items if _file_size(i) >= LOCAL_PARALLEL_BYTES]
    if len(large_local) > 1:
        parallel = set(large_local)
        local_items = [i for i in local_items if i not in parallel]
    else:
        large_local = []
    local_pool = (
        ThreadPoolExecutor(
            min(LOCAL_STREAMS, workers, len(large_local)),
            thread_name_prefix="torchfits-stage-copy",
        )
        if large_local
        else None
    )
    local_futures = (
        [local_pool.submit(one, item) for item in large_local] if local_pool else []
    )
    pool_size = min(workers, len(remote_items))
    # Small objects: the pool only moves bytes, and this thread promotes
    # each body under its entry lock as it lands -- one thread doing the
    # filesystem bookkeeping of many small files instead of every worker
    # contending for the interpreter and the directory. Two-tier caches,
    # refreshes and offline runs take the regular path.
    fast_root = root if root is not None else target_root
    # Many small filesystem files: one batch manifest instead of a lock file
    # and a sidecar per entry (see _cache_store.ensure_batch).
    if (
        len(local_items) > 1
        and not refresh
        and not store.offline()
        and (root is not None or len(store.tiers()) == 1)
    ):
        opened: list[tuple[str, Any]] = []
        try:
            for item in local_items:
                try:
                    opened.append((item, open_source(item)))
                except Exception as exc:  # collected; raised after all transfers
                    finish(item, None, False, exc)
            # Each source is reported as it lands, so progress is live and a
            # callback that raises stops the batch.
            store.ensure_batch(
                [source for _item, source in opened],
                Path(fast_root),
                pin=pin,
                progress=add_bytes,
                done=lambda i, path, fetched, error: finish(
                    opened[i][0], path, fetched, error
                ),
            )
        finally:
            for _item, source in opened:
                source.release()
        local_items = []
    batch = (
        pool_size > 1
        and not refresh
        and not store.offline()
        and (root is not None or len(store.tiers()) == 1)
    )
    if pool_size <= 1:
        for item in remote_items + local_items:
            one(item)
    else:
        with ThreadPoolExecutor(
            pool_size, thread_name_prefix="torchfits-stage"
        ) as pool:
            if batch:
                ahead = {pool.submit(fetch_ahead, item): item for item in remote_items}
                followups: list[Future[None]] = []
                queue = list(local_items)
                while ahead:
                    done, _ = wait(
                        ahead,
                        timeout=0 if queue else None,
                        return_when=FIRST_COMPLETED,
                    )
                    for landed in done:
                        item = ahead.pop(landed)
                        source, got = landed.result()
                        if isinstance(got, BaseException):
                            finish(item, None, False, got)
                        elif got.held is None:
                            finish(item, got.path, got.fetched, None)
                        else:
                            dest = store.entry_path(source.cache_key, fast_root)
                            try:
                                path = store.promote_small(
                                    source, dest, got, progress=add_bytes
                                )
                            except Exception:
                                followups.append(pool.submit(one, item))
                            else:
                                finish(item, path, True, None)
                    if not done and queue:
                        one(queue.pop(0))
                for item in queue:
                    one(item)
                for followup in followups:
                    followup.result()
            else:
                futures = [pool.submit(one, item) for item in remote_items]
                for item in local_items:
                    one(item)
                for future in futures:
                    future.result()
    if local_pool is not None:
        for future in local_futures:
            future.result()
        local_pool.shutdown()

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
