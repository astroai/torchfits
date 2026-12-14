"""An image is nulled by its last BLANK card, and only by an integer one.

CFITSIO keeps the last BLANK card it reads when it opens an image HDU and
nulls the pixels equal to it; astropy reads the same card. torchfits decided
from the first card whether the image had a null code at all, so
``BLANK = 'x'`` then ``BLANK = 2`` read as int16 with the 2s kept,
``BLANK = 2`` then ``BLANK = 'x'`` read as float32 with nothing nulled, and
``BLANK = T`` then ``BLANK = 2`` (read with NaN by 1.4.0) lost its nulls.
CFITSIO also reads a BLANK card with no value as the code 0, so stored 0s
read as NaN once BSCALE made the read float.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import torchfits

_DTYPES = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8"}


def _image(path, data, cards, *, bitpix=16):
    """A primary image of ``data`` with ``cards`` (raw text) after NAXISn."""
    data = np.asarray(data)
    header = [
        "SIMPLE  =                    T",
        f"BITPIX  = {bitpix:>20}",
        f"NAXIS   = {data.ndim:>20}",
        *(f"NAXIS{i + 1:<3}= {n:>20}" for i, n in enumerate(reversed(data.shape))),
        *cards,
        "END",
    ]
    raw = "".join(c.ljust(80) for c in header).encode("ascii")
    raw = raw.ljust(-(-len(raw) // 2880) * 2880, b" ")
    body = data.astype(_DTYPES[bitpix]).tobytes()
    body = body.ljust(-(-len(body) // 2880) * 2880, b"\0")
    path.write_bytes(raw + body)
    return str(path)


def _blank(value):
    return f"BLANK   = {value:>20}"


STORED = [[0, 2], [3, 5]]
N = float("nan")

# cards -> the values read (as astropy reads them), or None: the int16 values.
CASES = {
    "string then integer": (["BLANK   = 'x'", _blank(2)], [[0.0, N], [3.0, 5.0]]),
    "integer then string": ([_blank(2), "BLANK   = 'x'"], None),
    "two integers": ([_blank(2), _blank(5)], [[0.0, 2.0], [3.0, N]]),
    "logical then integer": ([_blank("T"), _blank(2)], [[0.0, N], [3.0, 5.0]]),
    "integer then no value": (
        [_blank(2), "BLANK   =                      / none"],
        None,
    ),
    "no value": (["BLANK   =                      / none"], None),
    "no value indicator": (["BLANK   0"], None),
    "float": ([_blank("2.0")], None),
    "zero": ([_blank(0)], [[N, 2.0], [3.0, 5.0]]),
    "no value under BSCALE": (
        ["BLANK   =                      / none", "BSCALE  =                  2.0"],
        [[0.0, 4.0], [6.0, 10.0]],
    ),
    "integer then no value under BZERO": (
        [_blank(2), "BLANK   =", "BZERO   =                 10.0"],
        [[10.0, 12.0], [13.0, 15.0]],
    ),
    "string then integer under BSCALE": (
        ["BLANK   = 'x'", _blank(2), "BSCALE  =                  2.0"],
        [[0.0, N], [6.0, 10.0]],
    ),
}


def _expected(want):
    if want is None:
        return torch.tensor(STORED, dtype=torch.int16)
    return torch.tensor(want, dtype=torch.float32)


@pytest.fixture(params=list(CASES), ids=list(CASES))
def case(request, tmp_path):
    cards, want = CASES[request.param]
    return _image(tmp_path / "b.fits", STORED, cards), _expected(want)


def _same(got, want):
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    torch.testing.assert_close(got, want, equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("mmap", [True, False])
def test_read(case, mmap):
    path, want = case
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _same(torchfits.read(path, mmap=mmap, use_cache=False), want)


def test_data_view(case):
    path, want = case
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torchfits.open(path) as hdul:
            view = hdul[0].data
            assert view.dtype == want.dtype
            _same(view[...], want)
            _same(view[1:2, 0:2], want[1:2])


def test_cutouts(case):
    path, want = case
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _same(torchfits.read_subset(path, 0, 0, 0, 2, 2), want)
        with torchfits.open_subset_reader(path, 0) as reader:
            _same(reader(1, 0, 2, 2), want[:, 1:2])


@pytest.mark.parametrize("bitpix, dtype", [(16, torch.float32), (32, torch.float64)])
@pytest.mark.parametrize(
    "cards, nulled",
    [
        (["BLANK   = 'x'", _blank(7)], 7),
        ([_blank("T"), _blank(7)], 7),
        (["BLANK   =", "BSCALE  =                  2.0"], None),
        ([_blank(7), "BLANK   =", "BSCALE  =                  2.0"], None),
    ],
)
def test_large_image(tmp_path, bitpix, dtype, cards, nulled):
    # Past 2 MiB a scaled image is decoded in pieces on the thread pool.
    stored = np.arange(2048 * 1024, dtype=np.int64).reshape(2048, 1024) % 11
    path = _image(tmp_path / "l.fits", stored, cards, bitpix=bitpix)
    scale = 2.0 if any(c.startswith("BSCALE") for c in cards) else 1.0
    want = torch.from_numpy(stored * scale).to(dtype)
    if nulled is not None:
        want[torch.from_numpy(stored == nulled)] = float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mmap in (True, False):
            _same(torchfits.read(path, mmap=mmap, use_cache=False), want)
        with torchfits.open(path) as hdul:
            assert hdul[0].data.dtype == dtype
            _same(hdul[0].data[100:300, 50:90], want[100:300, 50:90])
