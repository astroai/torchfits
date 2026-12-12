"""Variable-length columns of CFITSIO's unsigned codes ('PU', 'PV', 'PW').

Their elements were decoded as float32: 'PV' and 'PW' cells came back as
garbage floats and 'PU' as a heap-range error, because the reader sized
every element as 4 bytes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
from test_table_tform_v import _BLOCK, _card, _header

I_VALUES = [2, -3, 4, 5, -6]
CASES = [
    ("1PU", ">u2", [[1, 40000], [65535], [], [7], [32768, 2]]),
    ("1PV", ">u4", [[1, 3_000_000_000], [4_294_967_295], [], [7], [2**31, 2]]),
    ("1QV", ">u4", [[1, 3_000_000_000], [4_294_967_295], [], [7], [2**31, 2]]),
    ("1PW", ">u8", [[1, 2**63 + 5], [2**64 - 1], [], [7], [0, 2]]),
]


def _vla_table(path: Path, tform: str, dtype: str, cells: list[list[int]]) -> str:
    descriptor = ">i4" if "P" in tform else ">i8"
    heap = b""
    rows = np.zeros(len(cells), dtype=[("V", descriptor, (2,)), ("I", ">i2")])
    for i, cell in enumerate(cells):
        rows["V"][i] = (len(cell), len(heap))
        heap += np.array(cell, dtype=dtype).tobytes()
    rows["I"] = I_VALUES
    primary = _header([_card("SIMPLE", True), _card("BITPIX", 8), _card("NAXIS", 0)])
    extension = _header(
        [
            _card("XTENSION", "BINTABLE"),
            _card("BITPIX", 8),
            _card("NAXIS", 2),
            _card("NAXIS1", rows.itemsize),
            _card("NAXIS2", len(cells)),
            _card("PCOUNT", len(heap)),
            _card("GCOUNT", 1),
            _card("TFIELDS", 2),
            _card("TTYPE1", "V"),
            _card("TFORM1", f"{tform}({max(map(len, cells))})"),
            _card("TTYPE2", "I"),
            _card("TFORM2", "1I"),
        ]
    )
    data = rows.tobytes() + heap
    path.write_bytes(primary + extension + data + b"\0" * (-len(data) % _BLOCK))
    return str(path)


@pytest.mark.parametrize(("tform", "dtype", "cells"), CASES)
def test_unsigned_vla_cells_read_in_their_dtype(tmp_path, tform, dtype, cells):
    path = _vla_table(tmp_path / "v.fits", tform, dtype, cells)
    np_dtype = np.dtype(dtype).newbyteorder("=")
    value_type = pa.from_numpy_dtype(np_dtype)
    torch_dtype = torch.from_numpy(np.zeros(0, np_dtype)).dtype
    for got in (
        torchfits.table.read(path, hdu=1)["V"],
        torchfits.table.read(path, hdu=1, where="I > 99")["V"],  # no row
    ):
        assert got.type.value_type == value_type
    assert torchfits.table.read(path, hdu=1)["V"].to_pylist() == cells
    for got in (
        torchfits.table.read_torch(path, hdu=1, mmap=True)["V"],
        torchfits.table.read_torch(path, hdu=1, mmap=False)["V"],
        torchfits.read(path, hdu=1)["V"],
    ):
        assert [c.dtype for c in got] == [torch_dtype] * len(cells)
        assert [c.tolist() for c in got] == cells
