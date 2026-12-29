"""Edits of a table with astropy values in another unit than the column's.

``append_rows`` put 5000 m/s into a column in km/s as 5000.
"""

import numpy as np
import pytest

from torchfits import table

units = pytest.importorskip("astropy.units")
QTable = pytest.importorskip("astropy.table").QTable
Column = pytest.importorskip("astropy.table").Column


@pytest.fixture
def path(tmp_path):
    path = str(tmp_path / "speeds.fits")
    schema = {"v": {"unit": "km/s"}, "w": {"unit": "furlongs per moon"}}
    data = {name: np.arange(2.0) for name in ("v", "w", "x")}
    table.write(path, data, schema=schema)
    return path


EDITS = {
    "append_rows": lambda p, rows: table.append_rows(p, rows),
    "append_rows QTable": lambda p, rows: table.append_rows(p, QTable(rows)),
    "insert_rows": lambda p, rows: table.insert_rows(p, rows, row=2),
    "update_rows": lambda p, rows: table.update_rows(p, rows, slice(0, 2)),
    "replace_column": lambda p, rows: table.replace_column(
        p, *next(iter(rows.items()))
    ),
}


@pytest.mark.parametrize("edit", EDITS.values(), ids=EDITS)
def test_another_unit_is_refused_and_the_same_is_stored(path, edit):
    before = open(path, "rb").read()
    speeds = np.array([5000.0, 6000.0]) * units.m / units.s
    for values in (speeds, Column([1.0, 2.0], unit="s"), [1.0, 2.0] * units.one):
        with pytest.raises(ValueError, match="'v' is in km/s, and its new values"):
            edit(path, {"v": values})
    assert open(path, "rb").read() == before
    edit(path, {"v": speeds.to("km/s")})
    assert table.read(path)["v"].to_pylist()[-2:] == [5.0, 6.0]


@pytest.mark.parametrize("name", ["w", "x"])
def test_a_column_whose_unit_says_nothing_takes_any(path, name):
    table.append_rows(path, {name: [7.0] * units.m})
    assert table.read(path)[name].to_pylist()[-1] == 7.0


def test_replace_column_with_a_new_unit(path):
    table.replace_column(path, "v", [5.0, 6.0] * units.m, unit="m")
    field = table.schema(path, include_fits_metadata=True).field("v")
    assert field.metadata[b"fits_tunit"] == b"m"
