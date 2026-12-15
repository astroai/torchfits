"""Native thread caps: per process (set_num_threads) and per DataLoader worker."""

from __future__ import annotations

import os
import sys
from typing import Any

# The WorkerInfo of the DataLoader worker this process last shared its CPUs
# for: one check per worker process, then an identity test per call.
_SHARED_FOR: Any = None

# True once set_num_threads() was called in this process (or in the parent it
# was forked from): the caller's cap then wins over the worker share.
_EXPLICIT = False


def set_num_threads(threads: int) -> None:
    """Cap the threads torchfits' native code uses in this process.

    Like ``torch.set_num_threads`` for torchfits' own pool, which runs the
    tile decode and encode of compressed images and the parallel table
    decodes; ``torch.set_num_threads`` does not size it. The cap applies to
    every call that starts afterwards, from any thread. It cannot raise the
    pool above the size fixed at its first use (``TORCHFITS_NUM_THREADS``,
    else the CPUs the process may use, at most 64).

    Unlike ``TORCHFITS_NUM_THREADS``, which is read once per process, this
    works in a worker forked after the parent has read: call it in the
    worker's initializer, e.g. ``max(1, torchfits.get_num_threads() //
    workers)`` computed in the parent. Once called, the automatic share
    torchfits applies in ``DataLoader`` workers is left alone.

    Raises ``ValueError`` unless *threads* is an integer >= 1.
    """
    global _EXPLICIT
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}")
    from torchfits import _core

    _core.set_thread_limit(threads)
    _EXPLICIT = True


def get_num_threads() -> int:
    """Threads a native parallel call started now may use: the pool size,
    or the cap from ``set_num_threads`` (or a ``DataLoader`` worker's share)
    when lower."""
    from torchfits import _core

    count = int(_core.thread_count())
    limit = int(_core.thread_limit())
    return min(count, limit) if limit > 0 else count


def share_cpus_in_worker() -> None:
    """In a DataLoader worker, cap torchfits' native threads at this worker's
    share of the CPUs (at least one), unless ``TORCHFITS_NUM_THREADS`` is set
    or ``set_num_threads`` was called.

    PyTorch runs each worker with one intra-op thread: the workers are the
    parallelism. torchfits' own pool would otherwise decode with every CPU
    the process may use in each worker, N workers running N times that many
    threads. Four workers on a 4-CPU runner read RICE frames 1.1x slower than
    1.3.3, which decoded them on one thread. Eight workers in an 8-CPU CANFAR
    session, each calling ``torchfits.read()`` from a plain ``Dataset``, read
    RICE frames at 0.58x of fitsio's rate.

    Every public read calls this, not only torchfits' datasets. torch is not
    imported here: a process that has not loaded the DataLoader's worker
    module is not a worker.
    """
    global _SHARED_FOR
    if _EXPLICIT:
        return
    worker = sys.modules.get("torch.utils.data._utils.worker")
    if worker is None:
        return
    info = worker.get_worker_info()
    if info is None or info is _SHARED_FOR:
        return
    _SHARED_FOR = info
    if os.environ.get("TORCHFITS_NUM_THREADS"):
        return
    from torchfits import _core

    _core.set_thread_limit(max(1, _core.usable_cpus() // max(1, info.num_workers)))
