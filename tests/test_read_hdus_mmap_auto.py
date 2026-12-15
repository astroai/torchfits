"""``read_hdus`` resolves ``mmap`` as ``read`` does, ``"auto"`` by default.

``read()`` defaults to ``mmap="auto"``, a plain read: on Linux a pread into
the tensor is as fast as mapping the file or faster at every size, and
workers sharing files on a network file system wait on mapped pages
(``resolve_image_mmap``). ``read_hdus`` defaulted to ``mmap=True`` and
refused ``"auto"``.
"""

from __future__ import annotations

import pytest
import torch

import torchfits
from torchfits._io_engine import image as image_engine


@pytest.fixture
def mef(tmp_path):
    path = tmp_path / "mef.fits"
    planes = [
        torch.zeros(0),
        torch.arange(12, dtype=torch.int32).reshape(3, 4),
        torch.arange(12, dtype=torch.float32).reshape(3, 4),
    ]
    torchfits.write(str(path), planes, overwrite=True)
    return str(path), planes[1:]


@pytest.fixture
def seen(monkeypatch):
    calls: list[bool] = []
    real = image_engine._cpp.read_hdus_batch

    def spy(path, hdus, use_mmap):
        calls.append(use_mmap)
        return real(path, hdus, use_mmap)

    monkeypatch.setattr(image_engine._cpp, "read_hdus_batch", spy)
    return calls


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, False),
        ({"mmap": "auto"}, False),
        ({"mmap": " AUTO"}, False),
        ({"mmap": True}, True),
        ({"mmap": False}, False),
    ],
)
def test_mmap_resolves_like_read(mef, seen, kwargs, expected):
    path, planes = mef
    out = torchfits.read_hdus(path, [1, 2], **kwargs)
    assert seen == [expected]
    for got, want in zip(out, planes):
        assert torch.equal(got, want)


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_other_mmap_values_are_refused(mef, bad):
    path, _ = mef
    with pytest.raises(ValueError, match="mmap must be bool or 'auto'"):
        torchfits.read_hdus(path, [1, 2], mmap=bad)
