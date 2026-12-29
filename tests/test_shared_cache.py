"""A cache folder that several computers share."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

from _web import image, serve
from torchfits import _cache_store as store
from torchfits._sources import base as source_base
from torchfits._sources.http import HttpSource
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
