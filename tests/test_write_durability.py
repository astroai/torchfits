"""Durability of the atomic publish (TORCHFITS_FSYNC) and reclaiming the
temp files a crashed writer leaves behind (plan PF-9 follow-up)."""

from __future__ import annotations

import os

import pytest
import torch

import torchfits
from torchfits._io_engine import _file_ops


@pytest.fixture(autouse=True)
def _fresh_reclaim_state(monkeypatch):
    monkeypatch.setattr(_file_ops, "_reclaimed_dirs", set())


def _record_fsyncs(monkeypatch):
    synced: list[str] = []
    real_fsync = os.fsync

    def fsync(fd):
        synced.append(os.readlink(f"/proc/self/fd/{fd}"))
        return real_fsync(fd)

    monkeypatch.setattr(_file_ops.os, "fsync", fsync)
    return synced


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
@pytest.mark.parametrize("overwrite_existing", [False, True])
def test_fsync_env_syncs_file_and_directory(tmp_path, monkeypatch, overwrite_existing):
    path = tmp_path / "img.fits"
    if overwrite_existing:
        torchfits.write(str(path), torch.zeros(4), overwrite=True)
    synced = _record_fsyncs(monkeypatch)
    monkeypatch.setenv("TORCHFITS_FSYNC", "1")
    torchfits.write(str(path), torch.ones(4), overwrite=True)
    assert len(synced) == 2
    assert os.path.basename(synced[0]).endswith(".tmp.fits")  # the payload
    assert synced[1] == str(tmp_path)  # then the directory entry
    assert torch.equal(torchfits.read(str(path)), torch.ones(4))


@pytest.mark.parametrize("value", [None, "0", "off"])
def test_no_fsync_by_default(tmp_path, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("TORCHFITS_FSYNC", raising=False)
    else:
        monkeypatch.setenv("TORCHFITS_FSYNC", value)
    calls = []
    monkeypatch.setattr(_file_ops.os, "fsync", lambda fd: calls.append(fd))
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(4), overwrite=True)
    torchfits.write(str(path), torch.ones(4), overwrite=True)
    assert calls == []


def test_fsync_env_covers_table_and_hdu_edits(tmp_path, monkeypatch):
    path = tmp_path / "t.fits"
    torchfits.table.write(str(path), {"a": [1, 2, 3]}, overwrite=True)
    calls = []
    real_fsync = os.fsync
    monkeypatch.setattr(
        _file_ops.os, "fsync", lambda fd: (calls.append(fd), real_fsync(fd))[1]
    )
    monkeypatch.setenv("TORCHFITS_FSYNC", "yes")
    torchfits.table.write(str(path), {"a": [4, 5]}, overwrite=True)
    assert len(calls) == 2
    torchfits.insert_hdu(str(path), torch.zeros(2), index=1)
    assert len(calls) == 4


def test_stale_temp_files_are_reclaimed_on_next_publish(tmp_path, monkeypatch):
    stale = tmp_path / ".img.fits.0123456789abcdef.tmp.fits"
    stale_gz = tmp_path / ".x-gz.fedcba9876543210.tmp.fits.gz"
    fresh_other = tmp_path / ".other.fits.00112233445566ff.tmp.fits"
    user_files = [
        tmp_path / ".notes.tmp.fits",  # no 16-hex token
        tmp_path / "img.0123456789abcdef.tmp.fits",  # not hidden
    ]
    for p in [stale, stale_gz, fresh_other, *user_files]:
        p.write_bytes(b"old")
    real_time = _file_ops.time.time
    # Everything above is "a day and a bit" old by the writer's clock ...
    monkeypatch.setattr(
        _file_ops.time, "time", lambda: real_time() + _file_ops.STALE_TEMP_AGE_S + 60
    )
    torchfits.write(str(tmp_path / "img.fits"), torch.zeros(4), overwrite=True)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == sorted(["img.fits", *(p.name for p in user_files)])


def test_recent_temp_files_are_kept(tmp_path):
    live = tmp_path / ".img.fits.0123456789abcdef.tmp.fits"
    live.write_bytes(b"in flight")
    os.utime(live, (0, 0))  # backdated mtime (shutil.copy2) -- ctime is now
    torchfits.write(str(tmp_path / "img.fits"), torch.zeros(4), overwrite=True)
    assert live.read_bytes() == b"in flight"


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
@pytest.mark.parametrize("compress", [False, "RICE_1"])
def test_fsync_env_covers_the_image_stream_writer(tmp_path, monkeypatch, compress):
    path = tmp_path / "stream.fits"
    synced = _record_fsyncs(monkeypatch)
    monkeypatch.setenv("TORCHFITS_FSYNC", "1")
    with torchfits.image.writer(path, (4, 4), torch.int16, compress=compress) as w:
        w.write(torch.ones(4, 4, dtype=torch.int16))
    assert len(synced) == 2
    assert os.path.basename(synced[0]).endswith(".tmp.fits")
    assert synced[1] == str(tmp_path)


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", " YES ", "0", "off", ""])
def test_fsync_flags_agree_for_writes_ranges_and_decoded_entries(
    tmp_path, monkeypatch, value
):
    from torchfits import _decoded
    from torchfits._io_engine.range_cache import _fsync_enabled
    from torchfits._sources.base import durable

    monkeypatch.setenv("TORCHFITS_FSYNC", value)
    expected = value.strip().lower() in ("1", "true", "yes", "on")
    assert _file_ops._fsync_requested() == _fsync_enabled() == durable() == expected
    synced = []
    monkeypatch.setattr(os, "fsync", synced.append)
    with (tmp_path / "entry").open("wb") as output:
        output.write(b"payload")
        _decoded._maybe_fsync(output)
        assert bool(synced) == expected
