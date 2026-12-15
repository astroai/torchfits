"""A read that failed is not served again from CFITSIO's buffers.

CFITSIO recorded a 2880-byte record as loaded even when reading it failed,
and advanced its idea of the file position as if the read had succeeded
(extern/patches/cfitsio-4.7.0-read-error-record.patch). Through a handle
held open across the failure, a later read:

- of the same record served the bytes the failed read left in the buffer,
  with no error;
- of the next record skipped its seek and failed again (the short read's
  end-of-file mark), or read from the wrong place.

Each test cuts the file under a ``torchfits.open`` handle, reads (and
fails), puts the bytes back in place, and reads again through the same
handle. A file rewritten in place while a handle has it open, or a network
file system that fails a read once, gives the same sequence.

Each runs through stdio and through read-ahead windows
(extern/patches/cfitsio-4.7.0-readonly-read-ahead.patch), forced to a
4 KiB block: larger windows would hold the whole file from the first read
and serve it, cut or not, as CFITSIO's own buffer does a record it holds.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import torchfits
from torchfits import _core

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="cuts a file that an open handle holds"
)

BLOCK = 2880


@pytest.fixture(autouse=True, params=[-1, 4096], ids=["stdio", "windows"])
def read_policy(request: pytest.FixtureRequest) -> Iterator[int]:
    """Read files opened in the test through stdio, or 4 KiB windows."""
    previous = _core.read_block_bytes()
    torchfits.clear_file_cache()
    _core.set_read_block_bytes(request.param)
    try:
        yield request.param
    finally:
        _core.set_read_block_bytes(previous)
        torchfits.clear_file_cache()


def _card(key: str, value: object) -> str:
    if isinstance(value, bool):
        text = f"{'T' if value else 'F':>20}"
    elif isinstance(value, str):
        text = f"'{value:<8}'".ljust(20)
    else:
        text = f"{value:>20}"
    return f"{key:<8}= {text}".ljust(80)


def _header(*cards: str) -> bytes:
    raw = "".join(cards).encode() + b"END".ljust(80)
    return raw + b" " * (-len(raw) % BLOCK)


def _data(arr: np.ndarray) -> bytes:
    raw = arr.astype(">f4").tobytes()
    return raw + b"\0" * (-len(raw) % BLOCK)


def _write(path: Path, image: np.ndarray, primary: np.ndarray | None = None) -> bytes:
    """A primary HDU (``primary`` or no data) and a float32 IMAGE extension."""
    if primary is None:
        raw = _header(
            _card("SIMPLE", True),
            _card("BITPIX", 8),
            _card("NAXIS", 0),
            _card("EXTEND", True),
        )
    else:
        raw = _header(
            _card("SIMPLE", True),
            _card("BITPIX", -32),
            _card("NAXIS", 2),
            _card("NAXIS1", primary.shape[1]),
            _card("NAXIS2", primary.shape[0]),
            _card("EXTEND", True),
        ) + _data(primary)
    raw += _header(
        _card("XTENSION", "IMAGE"),
        _card("BITPIX", -32),
        _card("NAXIS", 2),
        _card("NAXIS1", image.shape[1]),
        _card("NAXIS2", image.shape[0]),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
    ) + _data(image)
    path.write_bytes(raw)
    return raw


def _restore(path: Path, raw: bytes) -> None:
    with open(path, "r+b") as f:  # in place: the open handle keeps its file
        f.write(raw)


# 100 rows of 400 bytes from offset 8640 (primary header and data, image
# header): file record 5 holds rows 15-20 whole, record 6 rows 22-27.
ROWS = np.arange(100 * 100, dtype=np.float32).reshape(100, 100) + 1000
SMALL = np.zeros((4, 4), np.float32)


def test_a_record_whose_read_failed_is_read_again(tmp_path: Path) -> None:
    path = tmp_path / "cut.fits"
    raw = _write(path, ROWS, primary=SMALL)
    with torchfits.open(str(path)) as f:
        f[0].data[:, :]
        os.truncate(path, 5 * BLOCK + 100)
        with pytest.raises(RuntimeError):
            f[1].data[15:16, :]
        _restore(path, raw)
        got = f[1].data[15:16, :]
    np.testing.assert_array_equal(got.numpy(), ROWS[15:16])


def test_a_read_after_a_failed_read_seeks(tmp_path: Path) -> None:
    path = tmp_path / "cut.fits"
    raw = _write(path, ROWS, primary=SMALL)
    with torchfits.open(str(path)) as f:
        f[0].data[:, :]
        os.truncate(path, 5 * BLOCK + 100)
        with pytest.raises(RuntimeError):
            f[1].data[15:16, :]
        _restore(path, raw)
        got = f[1].data[22:23, :]
    np.testing.assert_array_equal(got.numpy(), ROWS[22:23])


# Row 0 from offset 5760: columns 100-3099 and 3100-6099 are 12000 bytes
# each, which CFITSIO reads straight from the file (MINDIRECT is 8640).
WIDE = (np.arange(2 * 20000, dtype=np.float32) + 7).reshape(2, 20000)


def test_a_direct_read_after_a_failed_direct_read_seeks(tmp_path: Path) -> None:
    path = tmp_path / "wide.fits"
    raw = _write(path, WIDE)
    with torchfits.open(str(path)) as f:
        f[1].data[0:1, 3100:3101]  # loads the record the second run starts in
        os.truncate(path, 2 * BLOCK + 400 + 6000)
        with pytest.raises(RuntimeError):
            f[1].data[0:1, 100:3100]
        _restore(path, raw)
        got = f[1].data[0:1, 3100:6100]
    np.testing.assert_array_equal(got.numpy(), WIDE[0:1, 3100:6100])
