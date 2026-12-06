"""Cutouts on a network file system are read with concurrent preads, not mapped.

``TORCHFITS_NETWORK_FS=1`` takes that path on any file system. It must return
the same pixels as the mapped path for every stored type and FITS integer
convention, through ``read_subset`` and a subset reader, for each way it
reads a window: full-width rows as one run, nearby rows as one request with
the bytes between them skipped, rows far apart one by one, and groups of rows
longer than one ``preadv`` takes.
"""

import os

import numpy as np
import pytest
import torch

import torchfits

DTYPES = [
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.uint16,
    torch.int32,
    torch.uint32,
    torch.int64,
    torch.float32,
    torch.float64,
]
SHAPE = (23, 37)
BOXES = [
    (0, 0, 37, 23),  # the whole image
    (3, 4, 20, 17),  # nearby rows: one request per group
    (0, 5, 37, 9),  # full-width rows: one run
    (30, 20, 50, 40),  # clamped at the far corner
    (-5, -5, 3, 3),  # clamped at the origin
    (36, 22, 37, 23),  # the last pixel
]


def _image(dtype: torch.dtype, shape: tuple[int, int]) -> torch.Tensor:
    rng = np.random.default_rng(11)
    if dtype.is_floating_point:
        return torch.from_numpy(rng.standard_normal(shape)).to(dtype)
    info = torch.iinfo(dtype)
    values = rng.integers(info.min, info.max, size=shape, dtype=np.int64, endpoint=True)
    return torch.from_numpy(values).to(dtype)


def _want(data: torch.Tensor, box: tuple[int, int, int, int]) -> torch.Tensor:
    x1, y1, x2, y2 = box
    h, w = data.shape
    return data[max(y1, 0) : min(y2, h), max(x1, 0) : min(x2, w)]


def _cutouts(
    path: str, hdu: int, boxes: list[tuple[int, int, int, int]]
) -> list[torch.Tensor]:
    with torchfits.open_subset_reader(path, hdu=hdu) as reader:
        out = []
        for box in boxes:
            once = torchfits.read_subset(path, hdu, *box)
            torch.testing.assert_close(once, reader(*box), rtol=0, atol=0)
            out.append(once)
    return out


@pytest.mark.parametrize("hdu", [0, 1])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_preads_match_the_mapped_path(tmp_path, monkeypatch, dtype, hdu):
    data = _image(dtype, SHAPE)
    path = str(tmp_path / "image.fits")
    torchfits.write(path, data if hdu == 0 else [torch.zeros(0), data])
    monkeypatch.setenv("TORCHFITS_NETWORK_FS", "0")
    mapped = _cutouts(path, hdu, BOXES)
    monkeypatch.setenv("TORCHFITS_NETWORK_FS", "1")
    pread = _cutouts(path, hdu, BOXES)
    for box, a, b in zip(BOXES, mapped, pread):
        assert b.dtype == dtype
        torch.testing.assert_close(b, a, rtol=0, atol=0)
        torch.testing.assert_close(b, _want(data, box), rtol=0, atol=0)


def test_rows_far_apart_are_read_one_by_one(tmp_path, monkeypatch):
    # 320000-byte rows: a 4-pixel window leaves more than 256 KiB between rows.
    data = _image(torch.float64, (6, 40000))
    path = str(tmp_path / "wide.fits")
    torchfits.write(path, data)
    monkeypatch.setenv("TORCHFITS_NETWORK_FS", "1")
    boxes = [(100, 1, 104, 5), (39990, 0, 40000, 6), (0, 2, 40000, 4)]
    for box, got in zip(boxes, _cutouts(path, 0, boxes)):
        torch.testing.assert_close(got, _want(data, box), rtol=0, atol=0)


def test_groups_longer_than_one_preadv(tmp_path, monkeypatch):
    # 5000 rows in 8 groups of 625: more rows than one preadv's iovecs carry.
    data = _image(torch.uint16, (5000, 16))
    path = str(tmp_path / "tall.fits")
    torchfits.write(path, data)
    monkeypatch.setenv("TORCHFITS_NETWORK_FS", "1")
    boxes = [(2, 0, 5, 5000), (0, 13, 16, 4999), (15, 1, 16, 4097)]
    for box, got in zip(boxes, _cutouts(path, 0, boxes)):
        torch.testing.assert_close(got, _want(data, box), rtol=0, atol=0)


def test_a_truncated_file_fails_as_on_the_mapped_path(tmp_path, monkeypatch):
    data = _image(torch.float32, (64, 64))
    path = str(tmp_path / "short.fits")
    torchfits.write(path, data)
    with open(path, "r+b") as f:
        f.truncate(os.path.getsize(path) - 2 * 2880)
    errors = {}
    for force in ("0", "1"):
        monkeypatch.setenv("TORCHFITS_NETWORK_FS", force)
        with pytest.raises(Exception) as caught:
            torchfits.read_subset(path, 0, 0, 40, 64, 64)
        errors[force] = type(caught.value)
    assert errors["1"] is errors["0"]
