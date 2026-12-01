"""Row/column mutations wait out a read in flight on another thread.

A cached TableReader holds a CFITSIO handle open READONLY, and CFITSIO refuses
to reopen a file READWRITE while one is registered. The writers evicted the
caches and retried exactly once, so a read running on another thread at that
moment (its reader is checked out of the cache, out of reach of the eviction)
made ``delete_rows`` fail. The writers now keep evicting and retrying with a
short backoff while the path is a writable file.

Retrying alone could still starve: several threads reading back to back can
keep a READONLY handle open for the whole retry budget (the coverage build
did, every run). While a writer waits, new reads of that file now hold off
for it (bounded), so the writer gets in once the reads in flight end.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

import torchfits


# (reader threads, rows, pause between reads): the second case starved the
# writer on every run before readers yielded to it.
@pytest.mark.parametrize(
    "readers,n,pause", [(2, 200_000, 0.002), (6, 3_000_000, 0.0005)]
)
def test_delete_rows_succeeds_while_another_thread_reads(
    tmp_path, readers: int, n: int, pause: float
) -> None:
    path = str(tmp_path / "t.fits")
    torchfits.table.write(
        path,
        {"a": np.arange(n, dtype=np.float64), "b": np.arange(n, dtype=np.int32)},
        overwrite=True,
    )
    stop = threading.Event()
    reader_errors: list[BaseException] = []

    def reader() -> None:
        while not stop.is_set():
            try:
                torchfits.table.read_torch(path, mmap=False)
            except BaseException as exc:  # pragma: no cover - reported below
                reader_errors.append(exc)
            time.sleep(pause)

    threads = [threading.Thread(target=reader) for _ in range(readers)]
    for t in threads:
        t.start()
    try:
        for _ in range(15):
            torchfits.table.delete_rows(path, (0, 1))
            torchfits.table.update_rows(
                path, {"b": np.array([7], dtype=np.int32)}, row_slice=(0, 1), mmap=False
            )
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert not reader_errors
    data = torchfits.table.read_torch(path)
    assert data["a"].shape[0] == n - 15
    assert float(data["a"][0]) == 15.0
    assert int(data["b"][0]) == 7


def test_mutation_waits_for_a_slow_reader_to_close(tmp_path):
    path = str(tmp_path / "slow.fits")
    torchfits.table.write(path, {"a": np.arange(4)})
    reader = torchfits.open_table_reader(path)
    closer = threading.Thread(target=lambda: (time.sleep(2.5), reader.close()))
    closer.start()
    try:
        torchfits.table.delete_rows(path, (0, 1))
    finally:
        closer.join()
        reader.close()
    assert torchfits.table.read_torch(path)["a"].tolist() == [1, 2, 3]
