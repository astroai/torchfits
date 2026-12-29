"""Integers in list columns are written exactly, or refused.

A list of integers with a null is float64 for Arrow, pandas and polars, and
2**60 + 1 became 2**60 without a word. A list of uint64 values from an Arrow
table became float64 in ``append_rows`` even without a null.
"""

import numpy as np
import pytest

import torchfits
from torchfits import table

pa = pytest.importorskip("pyarrow")

BIG = 2**60 + 1  # float64 has no such number


def _forms(rows, inner=None):
    """The same lists of integers from several libraries."""
    arrow = pa.array(rows, pa.list_(inner or pa.int64()))
    yield "lists", {"v": rows}
    yield "arrow", pa.table({"v": arrow})
    yield "arrow array", {"v": arrow}
    try:
        import pandas as pd

        yield "pandas objects", pd.DataFrame({"v": pd.Series(rows, dtype=object)})
        typed = pd.Series(arrow, dtype=pd.ArrowDtype(arrow.type))
        yield "pandas", pd.DataFrame({"v": typed})
    except ImportError:
        pass
    try:
        import polars as pl

        yield "polars", pl.from_arrow(pa.table({"v": arrow}))
        if {len(row) for row in rows if row is not None} == {2}:
            kind = pl.Array(pl.UInt64 if inner == pa.uint64() else pl.Int64, 2)
            yield "polars arrays", pl.DataFrame({"v": pl.Series(rows, dtype=kind)})
    except ImportError:
        pass


def _stream(path, rows):
    with table.writer(path, overwrite=True) as out:
        out.write(rows)


def _insert(path, rows):
    table.write(path, {"i": [1, 2]}, overwrite=True)
    value = rows["v"]
    table.insert_column(path, "v", value)


WAYS = {
    "table.write": lambda path, rows: table.write(path, rows, overwrite=True),
    "write": lambda path, rows: torchfits.write(path, rows, overwrite=True),
    "writer": _stream,
    "insert_column": _insert,
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(
    "rows", [[[BIG, None], [1, 2]], [[-BIG, 1], [2, None]], [[BIG], [2, None]]]
)
def test_integers_that_a_null_would_round_are_refused(tmp_path, way, rows):
    path = str(tmp_path / "t.fits")
    for form, value in _forms(rows):
        with pytest.raises(ValueError, match="float64 does not hold"):
            WAYS[way](path, value)
            pytest.fail(f"{form}: {table.read(path).to_pydict()}")


@pytest.mark.parametrize("way", WAYS)
def test_small_integers_beside_a_null_are_written(tmp_path, way):
    path = str(tmp_path / "t.fits")
    for form, value in _forms([[7, None], [3]]):
        WAYS[way](path, value)
        cells = table.read(path)["v"].to_pylist()
        assert [[None if x != x else x for x in c] for c in cells] == [[7, None], [3]]


def test_a_fixed_length_with_a_null_is_exact_as_a_masked_array(tmp_path):
    """What the error of a list proposes."""
    path = str(tmp_path / "t.fits")
    rows = np.ma.MaskedArray([[BIG, 0], [1, 2]], mask=[[0, 1], [0, 0]])
    for write in WAYS.values():
        write(path, {"v": rows})
        assert table.read(path)["v"].to_pylist() == [[BIG, None], [1, 2]]
