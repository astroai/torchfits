"""Regression tests for the write fast paths (plan PF-9 / PF-12).

Each fast path must produce exactly the bytes and semantics of the path it
replaces; these tests pin that, plus the mechanism (so a refactor that
silently drops back to the slow path is caught).
"""

from __future__ import annotations

import errno
import os
import stat
import sys

import numpy as np
import pytest
import torch

import torchfits
import torchfits._C as C
from torchfits._io_engine import _file_ops

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="renameat2 is Linux-only"
)


@linux_only
def test_overwrite_publishes_with_exchange_not_rename(tmp_path, monkeypatch):
    """An overwrite swaps the names instead of renaming over the target.

    rename() over an existing file makes ext4/btrfs start writeback of the
    new file (2-3x the cost of the write itself); the swap does not.
    """
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(4, 4), overwrite=True)
    os.chmod(path, 0o640)
    inode_before = os.stat(path).st_ino

    def no_replace(*args, **kwargs):
        raise AssertionError("os.replace used for an overwrite")

    monkeypatch.setattr(_file_ops.os, "replace", no_replace)
    torchfits.write(str(path), torch.ones(4, 4), overwrite=True)
    monkeypatch.undo()

    assert os.stat(path).st_ino != inode_before
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o640
    assert torch.equal(torchfits.read(str(path)), torch.ones(4, 4))
    assert sorted(os.listdir(tmp_path)) == ["img.fits"], "old file left behind"


def test_overwrite_falls_back_to_replace_without_exchange(tmp_path, monkeypatch):
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(3), overwrite=True)
    monkeypatch.setattr(C, "exchange_paths", lambda a, b: errno.ENOSYS)
    torchfits.write(str(path), torch.full((3,), 7.0), overwrite=True)
    assert torch.equal(torchfits.read(str(path)), torch.full((3,), 7.0))
    assert sorted(os.listdir(tmp_path)) == ["img.fits"]


@linux_only
def test_exchange_paths_swaps_and_reports_errno(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"A")
    b.write_bytes(b"B")
    assert C.exchange_paths(str(a), str(b)) == 0
    assert (a.read_bytes(), b.read_bytes()) == (b"B", b"A")
    assert C.exchange_paths(str(a), str(tmp_path / "missing")) == errno.ENOENT
    assert np.array_equal(np.frombuffer(a.read_bytes(), np.uint8), [ord("B")])
