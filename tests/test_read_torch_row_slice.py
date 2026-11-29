"""``table.read_torch`` takes ``row_slice=`` like every other table read.

It only had the 1-based ``start_row`` / ``num_rows`` pair while ``read``,
``scan`` and the table datasets take a 0-based ``row_slice``; both forms now
select the same rows, and a window past the end is empty as in ``read``.
"""

from __future__ import annotations

import pytest
import torch

import torchfits


@pytest.fixture
def table_path(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(
        path, {"A": torch.arange(10), "B": torch.arange(10.0) * 2}, overwrite=True
    )
    return path


@pytest.mark.parametrize(
    "row_slice", [(2, 5), slice(2, 5), slice(8, None), (0, 10), (5, 5), (8, 100)]
)
def test_row_slice_matches_table_read(table_path, row_slice):
    got = torchfits.table.read_torch(table_path, row_slice=row_slice)
    window = row_slice if isinstance(row_slice, slice) else slice(*row_slice)
    expected = torchfits.table.read(table_path, row_slice=window)
    assert got["A"].tolist() == expected.column("A").to_pylist()
    assert got["B"].tolist() == expected.column("B").to_pylist()


def test_row_slice_equals_start_row_num_rows(table_path):
    new = torchfits.table.read_torch(table_path, row_slice=(3, 7))
    old = torchfits.table.read_torch(table_path, start_row=4, num_rows=4)
    assert torch.equal(new["A"], old["A"])
    assert new["A"].tolist() == [3, 4, 5, 6]


@pytest.mark.parametrize("row_slice", [(10, None), (20, 30)])
def test_window_past_the_end_is_empty(table_path, row_slice):
    got = torchfits.table.read_torch(table_path, row_slice=row_slice)
    assert got["A"].shape == (0,) and got["A"].dtype == torch.int64
    assert got["B"].shape == (0,)


def test_row_slice_with_where(table_path):
    got = torchfits.table.read_torch(table_path, row_slice=(2, 6), where="A > 2")
    assert got["A"].tolist() == [3, 4, 5]


def test_both_forms_are_refused(table_path):
    with pytest.raises(ValueError, match="row_slice= or start_row="):
        torchfits.table.read_torch(table_path, row_slice=(0, 2), start_row=3)
    with pytest.raises(ValueError, match="step must be 1"):
        torchfits.table.read_torch(table_path, row_slice=slice(0, 4, 2))
