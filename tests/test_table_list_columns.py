"""A list or tuple column of numbers is written as the array NumPy makes of
it, with its integers kept exact, on every table writer.

NumPy types a list of integers that int64 does not hold as float64 when an
integer int64 holds is among them, and as object past uint64. 1.4.0 wrote
``[1, 2**64 - 1]`` as a float64 column (2**64 - 1 read back as
1.8446744073709552e+19), refused ``[2**64 - 1]`` on ``table.write``,
``torchfits.write``, ``insert_hdu`` and ``HDUList``, and refused a
variable-length column whose Python-list cells mix ints and floats
(``[[1.5, 2], [3, 4]]``: "VLA column rows must share a single dtype"). A
list of integers is now int64 when int64 holds every one, else uint64
(stored under ``TZERO = 2**63``), else refused; the Python-list cells of a
variable-length column are typed together.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits
import torchfits.table as table

fits = pytest.importorskip("astropy.io.fits")

U64_MAX = 2**64 - 1


def _write_table(path, columns):
    table.write(str(path), columns, overwrite=True)
    return 1


def _write_file(path, columns):
    torchfits.write(str(path), columns, overwrite=True)
    return 1


def _write_stream(path, columns):
    with table.writer(str(path), overwrite=True) as writer:
        writer.write(columns)
    return 1


def _insert_hdu(path, columns):
    torchfits.write(str(path), np.zeros(2, dtype=np.float32), overwrite=True)
    torchfits.insert_hdu(str(path), columns, index=1)
    return 1


def _hdulist(path, columns):
    torchfits.HDUList([torchfits.TableHDU(columns)]).write(str(path), overwrite=True)
    return 1


def _insert_column(path, columns):
    ((name, values),) = columns.items()
    table.write(str(path), {"z": np.zeros(len(values))}, overwrite=True)
    table.insert_column(str(path), name, values)
    return 1


WRITERS = [
    _write_table,
    _write_file,
    _write_stream,
    _insert_hdu,
    _hdulist,
    _insert_column,
]


def _stored(path, hdu, name):
    with fits.open(path) as hdul:
        col = hdul[hdu].columns[name]
        return col.format, col.bzero, col.null


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__)
@pytest.mark.parametrize(
    "values",
    [[1, U64_MAX], [U64_MAX], (5, 2**63 + 1), [np.int64(1), U64_MAX]],
    ids=["mixed", "alone", "tuple", "numpy-scalar"],
)
def test_a_list_past_int64_is_written_as_uint64(tmp_path, writer, values):
    path = tmp_path / "t.fits"
    hdu = writer(path, {"a": values})
    fmt, bzero, _ = _stored(path, hdu, "a")
    assert fmt.endswith("K") and bzero == 2**63
    assert table.read(str(path), hdu=hdu).to_pydict()["a"] == [int(v) for v in values]
    with fits.open(path) as hdul:
        assert hdul[hdu].data["a"].tolist() == [int(v) for v in values]


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__)
def test_a_list_past_int64_with_nulls_keeps_its_values(tmp_path, writer):
    path = tmp_path / "t.fits"
    hdu = writer(path, {"a": [2**63 + 1, None, 7]})
    fmt, bzero, tnull = _stored(path, hdu, "a")
    assert fmt.endswith("K") and bzero == 2**63 and tnull is not None
    assert table.read(str(path), hdu=hdu).to_pydict()["a"] == [2**63 + 1, None, 7]


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__)
@pytest.mark.parametrize("values", [[-1, 2**63 + 1], [2**64], [3, None, -(2**63) - 1]])
def test_integers_no_64_bit_column_holds_are_refused(tmp_path, writer, values):
    path = tmp_path / "t.fits"
    with pytest.raises(ValueError, match=r"column 'a': its integers run from"):
        writer(path, {"a": values})


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__)
@pytest.mark.parametrize(
    ("cells", "dtype", "expected"),
    [
        ([[1.5, 2], [3, 4]], np.float64, [[1.5, 2.0], [3.0, 4.0]]),
        ([(1, 2), (3.5, 4)], np.float64, [[1.0, 2.0], [3.5, 4.0]]),
        ([[1.5, 2], [3]], np.float64, [[1.5, 2.0], [3.0]]),
        ([[True, False], [1, 0]], np.int64, [[1, 0], [1, 0]]),
        ([[1, U64_MAX], [3]], np.uint64, [[1, U64_MAX], [3]]),
    ],
    ids=["float-and-int", "tuples", "ragged", "bool-and-int", "uint64"],
)
def test_python_list_cells_are_typed_together(tmp_path, writer, cells, dtype, expected):
    path = tmp_path / "t.fits"
    hdu = writer(path, {"a": cells})
    assert _stored(path, hdu, "a")[0].startswith("1P")
    rows = table.read_torch(str(path), hdu=hdu)["a"]
    assert [np.asarray(row).dtype for row in rows] == [np.dtype(dtype)] * len(rows)
    assert [np.asarray(row).tolist() for row in rows] == expected


def test_insert_column_keeps_a_list_past_int64_exact(tmp_path):
    # The row writes typed such a list as uint64 under the column's inferred
    # float64 format: the column was stored under the uint64 TZERO, and 1
    # read back as 0.0.
    path = str(tmp_path / "t.fits")
    table.write(path, {"x": np.array([0.5, 1.5])}, overwrite=True)
    table.insert_column(path, "b", [1, U64_MAX])
    assert _stored(path, 1, "b")[:2] == ("1K", 2**63)
    assert table.read(path).to_pydict()["b"] == [1, U64_MAX]
    with pytest.raises(ValueError, match=r"column 'c': its integers run from -1"):
        table.insert_column(path, "c", [-1, 2**63 + 1])
    assert table.read(path).column_names == ["x", "b"]


@pytest.mark.parametrize("op", ["append_rows", "insert_rows"])
def test_row_writes_name_integers_past_uint64(tmp_path, op):
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": np.array([1, 2], dtype=np.uint64)}, overwrite=True)
    with pytest.raises(ValueError, match=r"column 'a': its integers run from"):
        if op == "append_rows":
            table.append_rows(path, {"a": [2**64]})
        else:
            table.insert_rows(path, {"a": [2**64]}, row=1)
    table.append_rows(path, {"a": [1, U64_MAX]})
    assert table.read(path).to_pydict()["a"] == [1, 2, 1, U64_MAX]


def test_a_float_list_keeps_numpy_typing(tmp_path):
    # A float among the integers makes the column float64, as NumPy types it.
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": [1.5, 2**63 + 1], "b": [1, 2]}, overwrite=True)
    assert _stored(path, 1, "a")[0] == "1D"
    assert _stored(path, 1, "b")[0] == "1K"


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__)
@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1.5, 2**64], [1.5, 2.0**64]),
        ([2**64, 1.5, None], [2.0**64, 1.5, None]),
        ([[1.5, 2**64], [3]], [[1.5, 2.0**64], [3.0]]),
    ],
    ids=["flat", "with-null", "cells"],
)
def test_a_float_among_integers_past_uint64_makes_them_float64(
    tmp_path, writer, values, expected
):
    # NumPy makes such a list an object array, which every writer refused
    # ("CFITSIO-native column types", "Cannot infer FITS TFORM").
    path = tmp_path / "t.fits"
    hdu = writer(path, {"a": values})
    assert _stored(path, hdu, "a")[0] in ("1D", "1PD(2)")
    got = table.read(str(path), hdu=hdu).to_pydict()["a"]
    if values[-1] is None:
        assert got[:2] == expected[:2] and np.isnan(got[2])
    else:
        assert got == expected


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__)
def test_a_bool_among_integers_past_int64_counts_as_an_integer(tmp_path, writer):
    # NumPy takes [True, 2] as int64 [1, 2]; [True, 2**63 + 1] went to float64.
    path = tmp_path / "t.fits"
    hdu = writer(path, {"a": [True, 2**63 + 1]})
    assert _stored(path, hdu, "a")[:2] == ("1K", 2**63)
    assert table.read(str(path), hdu=hdu).to_pydict()["a"] == [1, 2**63 + 1]
    with pytest.raises(ValueError, match=r"column 'a': its integers run from 1"):
        writer(tmp_path / "u.fits", {"a": [True, 2**64]})
