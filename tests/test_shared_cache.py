"""A cache folder that several computers and several users share."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

import torchfits
from _web import image, serve
from torchfits import _cache_store as store
from torchfits import _posix
from torchfits._io_engine import _read_pipeline
from torchfits._sources import base as source_base
from torchfits._sources import fs
from torchfits._sources.http import HttpSource
from torchfits.cli.main import main
from torchfits.data import FitsImageDataset, FitsImageIterableDataset, datasets
from torchfits.data.remote import resolve_local_path

NAME = "0" * 32 + ".fits"
needs_flock = pytest.mark.skipif(sys.platform == "win32", reason="has no flock")


@pytest.fixture
def web(monkeypatch):
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    with serve() as web:
        web.files["3.fits"] = image(3, 200)
        yield web


@pytest.fixture
def shared(tmp_path, monkeypatch):
    folder = tmp_path / "shared"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(folder))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    return folder


@needs_flock
def test_each_computer_writes_its_own_part(tmp_path, shared, monkeypatch):
    """Two of them wrote into one file with `stage(to=)` and `cache_dir=`, where the
    locks of one may not reach the other."""
    local = tmp_path / "local"
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(local))
    for folder, parts in ((shared, 2), (tmp_path / "to", 2), (local, 1)):
        names = set()
        for host in ("node1", "node2"):
            monkeypatch.setattr(store, "_HOST_TOKEN", host)
            names.add(store.partial_path(folder / NAME).name)
        assert len(names) == parts


def test_a_file_that_is_longer_than_it_was_sent(web, shared, monkeypatch):
    """What stands behind the last HDU is no fault of a FITS file, so only the number of
    bytes shows that somebody else has written to it, too."""
    download, times = HttpSource.download, []

    def with_more(self, tmp, **options):
        result = download(self, tmp, **options)
        times.append(result)
        if len(times) == 1:
            with open(tmp, "ab") as file:
                file.write(b"\0" * 2880)
            result = dataclasses.replace(result, payload=None)
        return result

    monkeypatch.setattr(HttpSource, "download", with_more)
    monkeypatch.setattr(source_base, "sleep", lambda seconds: None)
    path = resolve_local_path(web.url("3.fits"))
    assert len(times) == 2
    assert Path(path).read_bytes() == web.files["3.fits"]


@pytest.fixture
def give_away(monkeypatch):
    """Makes a file one of another user, which this one may only read."""
    theirs = []
    real_open, real_access = _posix.open, os.access

    def may_not_write(path):
        return any(
            os.path.exists(path) and os.path.samestat(os.stat(path), os.fstat(f))
            for f in theirs
        )

    def open_file(path, flags, *mode):
        if flags & (os.O_RDWR | os.O_WRONLY) and may_not_write(path):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real_open(path, flags, *mode)

    monkeypatch.setattr(_posix, "open", open_file)
    monkeypatch.setattr(
        os,
        "access",
        lambda path, mode: not may_not_write(path) and real_access(path, mode),
    )
    with contextlib.ExitStack() as opened:  # so that no other file gets its number
        yield lambda path: theirs.append(
            opened.enter_context(open(path, "rb")).fileno()
        )


@needs_flock
def test_a_lock_that_this_user_may_only_read(web, shared, give_away, monkeypatch):
    """Whoever came second could not fetch the file again once it was gone."""
    path = Path(resolve_local_path(web.url("3.fits")))
    path.unlink()
    give_away(store.lock_path(path))
    assert int(torchfits.read(resolve_local_path(web.url("3.fits")))[0, 0]) == 3
    # It still is a lock.
    held = store._try_entry_lock(path)
    monkeypatch.setenv("TORCHFITS_LOCK_TIMEOUT", "0.01")
    with pytest.raises(TimeoutError, match="has been held by another"):
        store.acquire_entry_lock(path)
    store._release(held)


@needs_flock
def test_a_lock_that_only_its_user_can_take(shared, give_away, monkeypatch):
    """NFS wants a file that is open for writing."""
    import fcntl

    shared.mkdir()
    store.lock_path(shared / NAME).touch()
    give_away(store.lock_path(shared / NAME))

    def on_nfs(fd, how):
        raise OSError(errno.EBADF, os.strerror(errno.EBADF))

    monkeypatch.setattr(fcntl, "flock", on_nfs)
    with pytest.raises(PermissionError, match="lock"):
        store.acquire_entry_lock(shared / NAME)


@needs_flock
def test_the_first_copy_to_a_node_needs_no_lock(web, shared, tmp_path, monkeypatch):
    """The file is complete in the shared folder, and another user has its lock file."""
    resolve_local_path(web.url("3.fits"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "local"))
    monkeypatch.setenv("TORCHFITS_LOCK_TIMEOUT", "0.01")
    held = store._try_entry_lock(store.entry_path(web.url("3.fits"), shared))
    path = Path(resolve_local_path(web.url("3.fits")))
    store._release(held)
    assert path.parent == tmp_path / "local"
    assert path.read_bytes() == web.files["3.fits"]
    assert web.asked("3.fits") == 1


@needs_flock
def test_a_part_of_another_user(web, shared, give_away):
    """The job of the other one was killed, and nobody else could fetch the file."""
    shared.mkdir()
    part = store.partial_path(store.entry_path(web.url("3.fits"), shared))
    part.write_bytes(web.files["3.fits"][:5000])
    etag = hashlib.sha256(web.files["3.fits"]).hexdigest()[:16]
    Path(f"{part}.meta").write_text(json.dumps({"etag": f'"{etag}"'}))
    give_away(part)
    path = Path(resolve_local_path(web.url("3.fits")))
    assert path.read_bytes() == web.files["3.fits"]


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="has no users")
def test_byte_ranges_of_another_user(web, tmp_path, monkeypatch):
    """Their files are private, and reading a part of a file of the web failed."""
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(tmp_path))
    theirs = tmp_path / "ranges"
    theirs.mkdir()
    info = theirs.stat()
    monkeypatch.setattr(
        _posix, "owned_by_other_user", lambda st: os.path.samestat(st, info)
    )
    with torchfits.open_subset_reader(web.url("3.fits")) as reader:
        assert int(reader.read_subset(0, 0, 2, 2)[0, 0]) == 3
    assert not list(theirs.iterdir())
    assert list((tmp_path / f"ranges-{os.getuid()}").iterdir())


@needs_flock
@pytest.mark.parametrize("times", [1, 100])
@pytest.mark.parametrize("is_there", [True, False])
def test_the_shared_file_goes_before_it_has_been_copied(
    web, shared, tmp_path, monkeypatch, is_there, times
):
    """Another computer makes room for its own files, and that ended a training."""
    url = web.url("3.fits")
    if is_there:
        resolve_local_path(url)
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "local"))
    real_copy, copies = fs.copy_file, []

    def copy_file(source, target):
        copies.append(source)
        if len(copies) <= times:
            store.remove_entry(Path(source))  # which leaves alone what is locked
        real_copy(source, target)

    monkeypatch.setattr(fs, "copy_file", copy_file)
    path = Path(resolve_local_path(url))
    assert path.parent == tmp_path / "local"
    assert path.read_bytes() == web.files["3.fits"]
    assert len(copies) == web.asked("3.fits") == 1 + is_there


@pytest.mark.parametrize("kind", [FitsImageDataset, FitsImageIterableDataset])
def test_a_file_that_is_back_when_the_error_is_explained(
    web, shared, monkeypatch, kind
):
    """It was gone when it was to be opened, and another process fetched it again a moment
    later. That was a RuntimeError, which ended the training."""
    explain, reads = _read_pipeline.raise_lookup_failure, []
    find = datasets._local_read_path

    def goes(path, **options):
        found = find(path, **options)
        reads.append(found)
        if len(reads) == 1:
            os.rename(found, found + ".away")
        return found

    def comes_back(path, *args, **options):
        if os.path.exists(f"{path}.away"):
            os.rename(f"{path}.away", path)
        return explain(path, *args, **options)

    monkeypatch.setattr(datasets, "_local_read_path", goes)
    monkeypatch.setattr(_read_pipeline, "raise_lookup_failure", comes_back)
    items = kind([web.url("3.fits")])
    item = items[0] if kind is FitsImageDataset else next(iter(items))
    image = item[0] if isinstance(item, tuple) else item
    assert float(image[0, 0, 0]) == 3.0 and len(reads) == 2


def test_prune_keeps_what_is_pinned_meanwhile(web, shared, monkeypatch, capsys):
    path = Path(resolve_local_path(web.url("3.fits")))
    match = store.match_entries

    def then_pin(entries, patterns):
        found = match(entries, patterns)
        store.set_pinned(path, True)
        return found

    monkeypatch.setattr(store, "match_entries", then_pin)
    assert main(["cache", "prune", "--all"]) == 0
    assert path.exists() and "or pinned by now" in capsys.readouterr().out
