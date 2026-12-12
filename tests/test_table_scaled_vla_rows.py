"""Row edits store the physical values of a scaled variable-length column.

``append_rows`` / ``insert_rows`` / ``update_rows`` cast the cells of a
``TSCAL`` / ``TZERO`` integer variable-length column to its stored dtype
before CFITSIO scaled them: the fraction was lost (10.5 in a ``1PI`` column
with ``TSCAL = 0.5``, ``TZERO = 10`` read back 10.0), and a value whose code
fits but whose number does not fit the stored dtype was refused.
"""

import hashlib

import numpy as np
import pytest

import torchfits.table as table

EDITS = {
    "append_rows": (lambda p, rows: table.append_rows(p, rows), -1),
    "insert_rows": (lambda p, rows: table.insert_rows(p, rows, row=0), 0),
    "update_rows": (lambda p, rows: table.update_rows(p, rows, slice(0, 1)), 0),
}


def _scaled(path, bscale, bzero=0.0):
    table.write(
        path,
        {"V": [np.array([1, 2], np.int16)]},
        schema={"V": {"format": "1PI", "bscale": bscale, "bzero": bzero}},
        overwrite=True,
    )


@pytest.mark.parametrize("edit", list(EDITS))
def test_scaled_vla_cells_keep_their_fraction(tmp_path, edit):
    path = str(tmp_path / "t.fits")
    _scaled(path, 0.5, 10.0)
    run, row = EDITS[edit]
    run(path, {"V": [np.array([10.5, 12.5, 9.0, 9.5])]})
    assert table.read_torch(path)["V"][row].tolist() == [10.5, 12.5, 9.0, 9.5]


@pytest.mark.parametrize("edit", list(EDITS))
def test_scaled_vla_cells_past_the_stored_dtype_fit_once_scaled(tmp_path, edit):
    path = str(tmp_path / "t.fits")
    _scaled(path, 2.0)
    run, row = EDITS[edit]
    run(path, {"V": [np.array([40000, -60000])]})  # codes 20000, -30000
    assert table.read_torch(path)["V"][row].tolist() == [40000.0, -60000.0]


@pytest.mark.parametrize("edit", list(EDITS))
def test_scaled_vla_code_out_of_range_writes_nothing(tmp_path, edit):
    path = str(tmp_path / "t.fits")
    _scaled(path, 0.001)
    before = hashlib.sha256(open(path, "rb").read()).digest()
    run, _ = EDITS[edit]
    with pytest.raises(ValueError, match="'V'.*stored range"):
        run(path, {"V": [np.array([100.0])]})  # code 100000
    assert hashlib.sha256(open(path, "rb").read()).digest() == before
