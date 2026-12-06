"""Cap a DataLoader worker's native threads at its share of the CPUs."""

from __future__ import annotations

import os
import sys
from typing import Any

# The WorkerInfo of the DataLoader worker this process last shared its CPUs
# for: one check per worker process, then an identity test per call.
_SHARED_FOR: Any = None


def share_cpus_in_worker() -> None:
    """In a DataLoader worker, cap torchfits' native threads at this worker's
    share of the CPUs (at least one), unless ``TORCHFITS_NUM_THREADS`` is set.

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
