"""Files on servers in jobs that run for a long time: downloads that begin again,
connections that the server has closed, thousands of files, and forked workers."""

from __future__ import annotations

import errno
import os
import signal
import socket
import time
from pathlib import Path

import pyarrow as pa
import pytest
import torch

import torchfits
from _web import Web, image
from torchfits import _cache_store, http_util, table
from torchfits._io_engine import range_cache, range_fetch, remote_partial
from torchfits._sources import base as source_base
from torchfits.data import FitsImageDataset, remote


ROWS = 60_000


def _table(path: Path, rows: int = ROWS) -> bytes:
    """A table with the numbers of its rows, and with some for each of them in the heap."""
    numbers = torch.arange(1, rows + 1, dtype=torch.int32)
    lists = [numbers[i : i + i % 3] for i in range(rows)] if rows < 5000 else None
    columns = {"A": numbers, "B": numbers.to(torch.float64) / 4}
    if lists is not None:
        columns["L"] = lists
    table.write(str(path), columns, overwrite=True)
    return path.read_bytes()


def _remove_ranges(tmp_path: Path) -> None:
    """What another program does when its budget is used up."""
    for name in (tmp_path / "cache" / "ranges").iterdir():
        if name.suffix != ".lock":
            name.unlink()


def _evict_here(tmp_path: Path) -> None:
    """The same, but done by this process."""
    cache = range_cache.default_range_cache()
    for name in cache.root.glob("*.json"):
        cache._evict(name.stem)


# --- a cache that somebody cleans while a scan runs ----------------------------------


@pytest.mark.parametrize("rows", [ROWS, 3000])
@pytest.mark.parametrize("clean", [_remove_ranges, _evict_here])
def test_a_scan_goes_on_in_a_new_local_copy(
    web: Web, tmp_path, monkeypatch, clean, rows
):
    """It once read the holes of the old one, so the rows were zeros."""
    web.files["t.fits"] = _table(tmp_path / "t.fits", rows)
    size = rows // 30
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 12 * size * 2)
    want = table.read(str(tmp_path / "t.fits"))
    got = []
    for number, batch in enumerate(table.scan(web.url("t.fits"), 1, batch_size=size)):
        got.append(batch)
        if number % 7 == 3:
            clean(tmp_path)
    assert pa.Table.from_batches(got).to_pydict() == want.to_pydict()
    numbers = []
    for number, part in enumerate(
        table.scan_torch(web.url("t.fits"), 1, columns=["A"], batch_size=size)
    ):
        numbers.append(part["A"])
        if number % 5 == 2:
            clean(tmp_path)
    assert torch.equal(torch.cat(numbers), torch.arange(1, rows + 1))


@pytest.mark.parametrize("number", range(1, 9))
def test_a_read_in_several_steps_has_all_of_them(web, tmp_path, monkeypatch, number):
    """When the local copy is evicted between two steps, the next ones go into a new
    one. What the first had put into the old one once read as zeros."""
    path = tmp_path / "many.fits"
    torchfits.write(str(path), torch.full((300, 300), 1.0))
    for hdu in range(1, 4):
        torchfits.insert_hdu(str(path), torch.full((300, 300), hdu + 1.0), hdu)
    web.files["many.fits"] = path.read_bytes()
    ensure, calls = range_cache.RangeEntry.ensure, []

    def ensure_and_evict(self, *args, **options):
        fetched = ensure(self, *args, **options)
        calls.append(fetched)
        if len(calls) == number:
            _remove_ranges(tmp_path)
        return fetched

    monkeypatch.setattr(range_cache.RangeEntry, "ensure", ensure_and_evict)
    images = torchfits.read(web.url("many.fits"), hdu=[0, 1, 2, 3])
    assert [t.unique().tolist() for t in images] == [[1], [2], [3], [4]]


def test_a_table_that_changes_on_the_server_ends_the_scan(web, tmp_path, monkeypatch):
    web.files["t.fits"] = _table(tmp_path / "t.fits")
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 12 * 2000)
    batches = table.scan(web.url("t.fits"), 1, batch_size=2000)
    next(batches)
    web.files["t.fits"] = _table(tmp_path / "t.fits", ROWS + 1)
    with pytest.raises(range_fetch.RangeSourceChanged, match="remote file changed"):
        for _ in batches:
            pass
    # Somebody else can read the new one.
    assert table.read(web.url("t.fits")).num_rows == ROWS + 1


def test_a_long_scan_keeps_its_local_copy(web, tmp_path, monkeypatch):
    """Who finds everything here has to say, too, that the copy is in use."""
    web.files["t.fits"] = _table(tmp_path / "t.fits")
    entry = remote_partial.open_entry(web.url("t.fits"))
    entry.ensure([(0, entry.size)])
    os.utime(entry.index_path, (1, 1))
    entry.ensure([(0, 100)])
    assert entry.index_path.stat().st_mtime == 1  # it said so just now
    monkeypatch.setattr(range_cache, "TOUCH_AGAIN_S", -1.0)
    entry.ensure([(0, 100)])
    assert entry.index_path.stat().st_mtime > 1


def test_a_folder_that_is_gone_is_made_again(web, tmp_path):
    web.files["a.fits"] = image(3.0)
    entry = remote_partial.open_entry(web.url("a.fits"))
    torchfits.clear_all_caches()
    assert not (tmp_path / "cache").exists()
    entry.ensure([(0, entry.size)])
    assert torchfits.read(web.url("a.fits"))[2, 2] == 3.0


# --- downloads that begin again ------------------------------------------------------


@pytest.mark.parametrize("has_conditions", [True, False])
@pytest.mark.parametrize("is_longer", [True, False])
def test_a_download_has_one_version(web, monkeypatch, has_conditions, is_longer):
    """A server that does not know If-Range sends the rest of another version."""
    web.has_conditions = has_conditions
    web.files["a.fits"] = image(1, 700)
    web.cut = lambda path: 1_300_000
    monkeypatch.setenv("TORCHFITS_FETCH_RETRIES", "0")
    with pytest.raises(OSError, match="short download"):
        torchfits.stage(web.url("a.fits"))
    web.files["a.fits"] = image(2, 700 + is_longer)
    web.cut = lambda path: None
    [name] = torchfits.stage(web.url("a.fits"))
    assert torchfits.read(name).unique().tolist() == [2]
    # Without a change, it goes on where it was.
    web.files["b.fits"] = image(3, 700)
    web.cut = lambda path: 1_300_000
    with pytest.raises(OSError, match="short download"):
        torchfits.stage(web.url("b.fits"))
    web.cut = lambda path: None
    [name] = torchfits.stage(web.url("b.fits"))
    assert torchfits.read(name).unique().tolist() == [3]
    assert web.log[-1] == ("b.fits", 206, 1_300_000)


# --- forked workers ------------------------------------------------------------------


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_child_has_no_lock_of_its_parent(web):
    """A thread can have any of them in the moment of the fork."""
    web.files["a.fits"] = image(3)
    held = [remote._prefetch_lock, remote._commit_guard]
    held += [_cache_store._verified_lock, _cache_store._stats_lock]
    held += [remote._prefetch_slots] * remote.PREFETCH_CONCURRENCY
    for lock in held:
        lock.acquire()
    try:
        child = os.fork()
        if child == 0:
            signal.alarm(20)
            try:
                remote.prefetch_urls([web.url("a.fits")])
                name = remote.resolve_local_path(web.url("a.fits"))
                os._exit(0 if torchfits.read(name)[0, 0] == 3 else 1)
            finally:
                os._exit(2)
    finally:
        for lock in held:
            lock.release()
    assert os.waitpid(child, 0)[1] == 0


# --- connections that the server has closed ------------------------------------------


@pytest.mark.parametrize("number", [errno.ECONNRESET, errno.ECONNREFUSED])
@pytest.mark.parametrize(
    "value_of",
    [
        lambda url: torchfits.read(url),
        lambda url: torchfits.read(remote.resolve_local_path(url)),
        lambda url: FitsImageDataset([url], return_label=False)[0],
    ],
)
def test_a_server_that_refuses_a_connection_is_asked_again(
    web, monkeypatch, value_of, number
):
    """A server does so when too many clients come at the same time, or it restarts."""
    web.files["a.fits"] = image(7)
    connect, asked = socket.create_connection, []

    def refuse_twice(*args, **options):
        asked.append(args)
        if len(asked) <= 2:
            raise OSError(number, os.strerror(number))
        return connect(*args, **options)

    monkeypatch.setattr(socket, "create_connection", refuse_twice)
    monkeypatch.setattr(source_base, "_BACKOFF_BASE", 0.001)
    assert value_of(web.url("a.fits")).unique() == 7

    def never(*args, **options):
        raise OSError(number, os.strerror(number))

    range_fetch.close_connection_pools()
    monkeypatch.setattr(socket, "create_connection", never)
    with pytest.raises(OSError, match="failed to connect to 127.0.0.1"):
        value_of(web.url("b.fits"))


def test_connections_that_are_closed_by_now(web, monkeypatch):
    """A server closes them after some seconds. Several old ones once used up all tries."""
    monkeypatch.setenv("TORCHFITS_FETCH_RETRIES", "0")
    for number in range(34):
        web.files[f"{number}.fits"] = image(number)
    web.idle = 0.5
    web.wait = lambda path: 0.05  # so that each of them needs a connection
    urls = [web.url(f"{number}.fits") for number in range(34)]
    torchfits.stage(urls[:16])
    pools = [pool for pool in http_util._pools.values() if pool.port == web.port]
    assert sum(pool._idle.qsize() for pool in pools) > 4
    time.sleep(1.2)
    [name] = torchfits.stage(urls[16])
    assert torchfits.read(name)[0, 0] == 16
    torchfits.stage(urls[17:33])
    time.sleep(1.2)
    assert torchfits.read_header(urls[33])["NAXIS1"] == 40


# --- the budget of the cache, and new versions ---------------------------------------


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize("some_are_there", [False, True])
def test_pinned_files_stay(web, monkeypatch, workers, some_are_there):
    """They were pinned after they had arrived, and the next one evicted them."""
    for number in range(24):
        web.files[f"{number}.fits"] = image(number, 100)
    urls = [web.url(f"{number}.fits") for number in range(24)]
    if some_are_there:
        torchfits.stage(urls[::3])
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "100000")  # two of them
    names = torchfits.stage(urls, pin=True, workers=workers)
    values = [int(torchfits.read(name)[0, 0]) for name in names]
    assert values == list(range(24))
    assert all(_cache_store.is_pinned(Path(name)) for name in names)


def test_nothing_stays_of_a_pinned_file_that_does_not_arrive(web):
    with pytest.raises(FileNotFoundError):
        torchfits.stage(web.url("no.fits"), pin=True)
    [folder] = [tier.root for tier in _cache_store.tiers()]
    assert [name for name in os.listdir(folder) if not name.endswith(".lock")] == []


def test_a_refresh_sees_every_change(web):
    """Also of a server that says nothing about versions."""
    web.has_etag = False
    web.files["a.fits"] = image(1)
    torchfits.stage(web.url("a.fits"))
    web.files["a.fits"] = image(2)
    [name] = torchfits.stage(web.url("a.fits"), refresh=True)
    assert torchfits.read(name)[0, 0] == 2


def test_a_busy_server_is_asked_again_for_the_version(web, monkeypatch):
    """One 503 made ``stage(refresh=True)`` give up."""
    there, waits = web.url("a.fits"), []
    web.files["a.fits"] = image(1)
    [name] = torchfits.stage(there)
    monkeypatch.setattr(source_base, "sleep", waits.append)
    before = web.asked("a.fits")
    tries = source_base.fetch_retries()
    web.status = lambda path: 503 if web.asked(path) - before < tries else None
    torchfits.stage(there, refresh=True)
    assert len(waits) == tries
    web.files["a.fits"] = image(2)
    torchfits.stage(there, refresh=True)
    assert torchfits.read(name)[0, 0] == 2
    # Not for ever, and not after an answer that stays the same.
    waits.clear()
    web.status = lambda path: 503
    with pytest.raises(torchfits.TransientFetchError):
        torchfits.stage(there, refresh=True)
    assert len(waits) == tries
    waits.clear()
    web.status = lambda path: 404
    with pytest.raises(OSError):
        torchfits.stage(there, refresh=True)
    assert not waits


@pytest.mark.parametrize("has_tiers", [False, True])
def test_a_refresh_keeps_the_copy_until_a_new_one_is_here(
    web, tmp_path, monkeypatch, has_tiers
):
    """A server that fails in the middle once took the good copy, and the pin."""
    if has_tiers:
        monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "local"))
    monkeypatch.setenv("TORCHFITS_FETCH_RETRIES", "0")
    web.files["a.fits"] = image(1)
    [name] = torchfits.stage(web.url("a.fits"), pin=True)
    web.files["a.fits"] = image(2)
    web.cut = lambda path: 100
    with pytest.raises(OSError, match="short download"):
        torchfits.stage(web.url("a.fits"), refresh=True)
    assert torchfits.read(name)[0, 0] == 1
    assert FitsImageDataset(web.url("a.fits"), return_label=False)[0].flatten()[0] == 1
    web.cut = lambda path: None
    assert torchfits.stage(web.url("a.fits"), refresh=True)[0] == name
    assert torchfits.read(name)[0, 0] == 2
    assert _cache_store.is_pinned(Path(name))


def test_an_entry_that_another_process_has_decoded_can_be_pinned(web, monkeypatch):
    """Who waited for it had its lock, and waited for that once more to pin it."""
    from torchfits import _decoded

    web.files["a.fits"] = image(1)
    [name] = torchfits.stage(web.url("a.fits"), decode="blocks")
    looks = iter([False, True])
    is_current = _decoded.is_current
    monkeypatch.setattr(
        _decoded, "is_current", lambda *args: next(looks, True) and is_current(*args)
    )
    signal.alarm(20)
    try:
        staged = torchfits.stage(web.url("a.fits"), decode="blocks", pin=True)
    finally:
        signal.alarm(0)
    assert all(_cache_store.is_pinned(Path(path)) for path in staged.decoded.values())


# --- the cache for parts of files ----------------------------------------------------


def test_files_that_are_not_of_the_cache_stay(web, tmp_path, monkeypatch):
    """TORCHFITS_RANGE_CACHE can name a folder with files of its owner. The budget
    once took a FITS file there, as the entry that nobody had used for longest."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path))
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_BYTES", "1")
    monkeypatch.setattr(range_cache, "EVICT_GRACE_S", -1.0)
    mine = tmp_path / "my-galaxy.fits"
    mine.write_bytes(image(5, 300))
    for number in range(2):
        web.files[f"{number}.fits"] = image(number, 900)
        torchfits.read(web.url(f"{number}.fits"))
    assert len(list(tmp_path.glob("*-*-*.fits"))) == 1  # the other one was evicted
    assert torchfits.read(str(mine))[0, 0] == 5
    range_cache.default_range_cache().clear()
    assert not list(tmp_path.glob("*-*-*.fits"))
    assert torchfits.read(str(mine))[0, 0] == 5


def _open_files() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_files_on_servers_do_not_stay_open(web, monkeypatch):
    monkeypatch.setattr(range_cache, "MOST_OPEN", 5)
    for number in range(40):
        web.files[f"{number}.fits"] = image(number)
    torchfits.read(web.url("0.fits"))
    before = _open_files()
    for _ in range(2):
        for number in range(40):
            assert torchfits.read(web.url(f"{number}.fits"))[0, 0] == number
    assert _open_files() < before + 12
    assert all(web.asked(f"{number}.fits") <= 2 for number in range(40))


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_removed_files_take_no_room(web, tmp_path, monkeypatch):
    """A file that is removed takes room on the disk until everybody has closed it."""

    def removed() -> list[str]:
        fds = Path("/proc/self/fd").iterdir()
        names = [os.readlink(fd) for fd in fds if os.path.islink(fd)]
        return [name for name in names if str(ranges) in name and "(del" in name]

    ranges = tmp_path / "cache" / "ranges"
    for number in range(4):
        web.files[f"{number}.fits"] = image(number)
        torchfits.read(web.url(f"{number}.fits"))
    assert len(list(ranges.glob("*-*.fits"))) == 4
    monkeypatch.setattr(range_cache, "EVICT_GRACE_S", -1.0)
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_BYTES", "1")
    web.files["last.fits"] = image(5)
    torchfits.read(web.url("last.fits"))
    assert len(list(ranges.glob("*-*.fits"))) == 1
    assert not removed()
    torchfits.clear_all_caches()
    assert not removed() and not ranges.exists()
