"""The TNULL a writer picks for an integer column with nulls that has none.

Every writer that makes one up (``table.write``, ``table.writer``,
``insert_column``, vector cells) picks it so: the dtype's most negative value
(its largest for an unsigned dtype), else its other extreme, else the
smallest value no cell holds. In an ASCII table the pick is an integer the
column's ``Iw`` field holds whose text no full-width field begins with
(CFITSIO reads ``TNULLn`` as a prefix of the field).

Before, the one-shot writers and ``table.writer`` searched past the extremes
only for an 8- or 16-bit column: a 32- or 64-bit column holding both ends of
its range was refused ("uses every int64 value", which 1.4.0's
``table.writer`` raised too). An ASCII ``uint64`` column got ``2**64 - 1``,
which no ``I20`` field reads as an integer ("outside the 64-bit integer
range"), a narrow ``schema=`` field got a TNULL that does not fit it, and the
smallest free value of an ``I3`` field could be the prefix of a full-width
one (``'1'`` with ``150`` in the column). ``insert_column`` refused integers
with nulls that float64 does not hold, which ``table.write`` stores under a
TNULL it picks.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

import torchfits.table as table
from torchfits._io_engine._write_helpers import pick_integer_tnull

fits = pytest.importorskip("astropy.io.fits")

I64 = np.iinfo(np.int64)
U64_MAX = 2**64 - 1


@pytest.mark.parametrize(
    ("values", "dtype", "expected"),
    [
        ([1, 2], np.int32, -(2**31)),
        ([-(2**31), 2], np.int32, 2**31 - 1),
        ([-(2**31), 2**31 - 1], np.int32, -(2**31) + 1),
        ([-(2**31), -(2**31) + 1, 2**31 - 1], np.int32, -(2**31) + 2),
        ([int(I64.min), int(I64.max)], np.int64, int(I64.min) + 1),
        ([0, U64_MAX], np.uint64, 1),
        ([0, 1, 2, U64_MAX], np.uint64, 3),
        ([5], np.uint8, 255),
        ([0, 255], np.uint8, 1),
        (list(range(-128, 128)), np.int8, None),
        ([], np.int16, -(2**15)),
    ],
)
def test_the_pick_is_an_extreme_else_the_smallest_free_value(values, dtype, expected):
    assert pick_integer_tnull(np.array(values, dtype=dtype), dtype) == expected


@pytest.mark.parametrize(
    ("values", "dtype", "width", "expected"),
    [
        # The field reads as int64: uint64's largest value is past it.
        ([1, 3], np.uint64, 20, 2**63 - 1),
        # A narrow field: its own ends.
        ([1, 3], np.int16, 3, -99),
        ([-99, 3], np.int16, 3, 999),
        # '1' and '2' begin the full-width fields of 150 and 255.
        ([0, 255, 150], np.uint8, 3, 3),
        # '-9' ... '-1' begin -98 ... -10; '0' begins no field.
        ([-99, 999, *range(-98, -9)], np.int16, 3, 0),
        (list(range(0, 10)), np.int16, 1, None),
    ],
)
def test_an_ascii_pick_fits_its_field(values, dtype, width, expected):
    got = pick_integer_tnull(np.array(values, dtype=dtype), dtype, width=width)
    assert got == expected


def _tnull(path, hdu=1, column=1):
    with fits.open(path) as hdul:
        return hdul[hdu].header.get(f"TNULL{column}")


@pytest.mark.parametrize(
    ("dtype", "tnull"),
    [(np.int64, int(I64.min) + 1), (np.uint64, 1 - 2**63)],
)
def test_table_write_keeps_a_column_holding_both_ends(tmp_path, dtype, tnull):
    path = str(tmp_path / "t.fits")
    info = np.iinfo(dtype)
    values = [int(info.min), 5, int(info.max), 0]
    data = np.ma.masked_array(np.array(values, dtype=dtype), [0, 0, 0, 1])
    table.write(path, {"a": data}, overwrite=True)
    assert _tnull(path) == tnull  # the stored code (uint64: under TZERO)
    assert table.read(path).to_pydict()["a"] == values[:3] + [None]


@pytest.mark.parametrize("typ", [pa.int32(), pa.uint32(), pa.int64(), pa.uint64()])
def test_table_writer_keeps_a_column_holding_both_ends(tmp_path, typ):
    path = str(tmp_path / "t.fits")
    info = np.iinfo(typ.to_pandas_dtype())
    values = [int(info.min), None, int(info.max), 7]
    with table.writer(path, overwrite=True) as writer:
        writer.write(pa.table({"a": pa.array(values, type=typ)}))
    assert table.read(path).to_pydict()["a"] == values


def test_a_vector_column_holding_both_ends_keeps_its_nulls(tmp_path):
    path = str(tmp_path / "t.fits")
    values = [[int(I64.min), int(I64.max)], [None, 3]]
    arr = pa.array(values, type=pa.list_(pa.int64(), 2))
    table.write(path, pa.table({"v": arr}), overwrite=True)
    assert _tnull(path) == int(I64.min) + 1
    assert table.read(path).to_pydict()["v"] == values


def _ascii_write(path, data, schema=None):
    table.write(path, data, table_type="ascii", schema=schema, overwrite=True)


def _ascii_stream(path, data, schema=None):
    ((name, values),) = data.items()
    arrow = pa.array(
        np.ma.getdata(values).tolist(),
        mask=np.ma.getmaskarray(values),
        type=pa.from_numpy_dtype(values.dtype),
    )
    with table.writer(path, table_type="ascii", schema=schema, overwrite=True) as w:
        w.write(pa.table({name: arrow}))


@pytest.mark.parametrize("write", [_ascii_write, _ascii_stream])
@pytest.mark.parametrize(
    ("values", "dtype", "schema", "tnull"),
    [
        ([1, 0, 3], np.uint64, None, 2**63 - 1),
        ([1, 0, 3], np.int16, {"a": {"format": "I3"}}, -99),
        ([0, 255, 150, 0], np.uint8, None, 3),
    ],
    ids=["uint64", "narrow-field", "prefix"],
)
def test_an_ascii_writer_picks_a_tnull_its_field_holds(
    tmp_path, write, values, dtype, schema, tnull
):
    path = str(tmp_path / "t.fits")
    mask = [False] * len(values)
    mask[1 if len(values) == 3 else 3] = True
    data = np.ma.masked_array(np.array(values, dtype=dtype), mask)
    write(path, {"a": data}, schema)
    assert _tnull(path) == tnull
    expected = [None if m else v for v, m in zip(values, mask)]
    assert table.read(path).to_pydict()["a"] == expected
    with fits.open(path) as hdul:  # astropy reads a null integer field as 0
        assert hdul[1].data["a"].tolist() == [
            0 if m else v for v, m in zip(values, mask)
        ]


@pytest.mark.parametrize("table_type", ["binary", "ascii"])
def test_insert_column_picks_a_tnull_as_table_write_does(tmp_path, table_type):
    path = str(tmp_path / "t.fits")
    table.write(path, {"z": np.arange(3)}, table_type=table_type, overwrite=True)
    values = [2**63 + 1, None, 7] if table_type == "binary" else [1, None, 3]
    table.insert_column(path, "a", values)
    assert _tnull(path, column=2) is not None
    assert table.read(path).to_pydict()["a"] == values
