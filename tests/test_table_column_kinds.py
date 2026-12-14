"""Values under a column's format: one rule for their kinds on every writer.

``L`` stores booleans; ``X`` booleans, or uint8 values one per bit; ``B``,
``I``, ``J``, ``K``, ``E``, ``D`` (and an ASCII ``F``) numbers; ``C`` and
``M`` numbers and complex values; ``A`` text. A fixed-width format stores a
value, or a cell of its repeat, per row; cells of different lengths go only
in a variable-length (``P``/``Q``) column, whose cells hold values of the
kinds its element code stores, a value for a row being a cell of one.
``table.write``, ``table.writer``, compressed tables, the column writes
(``insert_column`` / ``replace_column`` with ``format=``) and the row
mutations refuse values of another kind before anything is written, with a
``TypeError`` (also a ``ValueError`` and a ``RuntimeError``) that names the
column, what it holds and its format.

1.4.0, and the series until this rule, refused most of them with an opaque
CFITSIO error (``Failed to write table column``, ``std::bad_cast``), and
wrote some of them wrong: cells of different lengths under a fixed format as
extra rows (``NAXIS2`` grown, the other columns padded with zeros); cells of
one length under a format of another repeat as rows too, or as complex
pairs; text in an ASCII number field as a file neither torchfits nor
astropy reads; real cells
of a ``PC`` / ``PM`` column as complex pairs; numbers, booleans and cells
into a character column as their text (``True`` as ``"Tr"``, a cell as
``"[9"``); anything into a variable-length logical column as True; booleans
into a complex or variable-length numeric column as 1 and 0. A flat array
of values for a variable-length column failed (``std::bad_cast``, or
``VLA values must be a list/tuple of arrays``); it is now a cell of one
value per row, as ``update_rows`` took a list of numbers in 1.4.0.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import torchfits  # noqa: E402
import torchfits.table as table  # noqa: E402
from torchfits import TorchFitsError  # noqa: E402


def _write(path, data, **kwargs):
    table.write(path, data, overwrite=True, **kwargs)


def _writer(path, data, **kwargs):
    with table.writer(path, overwrite=True, **kwargs) as stream:
        stream.write(data)


def _compressed(path, data, **kwargs):
    table.write(path, data, overwrite=True, compress=True, **kwargs)


WRITERS = {"write": _write, "writer": _writer, "compressed": _compressed}

CELLS = [np.array([1.0]), np.array([2.0, 3.0])]  # of different lengths
CELLS2 = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]  # of one length


def _kind_message(name, what, fmt):
    return re.escape(
        f"Column '{name}' holds {what}, which its FITS format '{fmt}' cannot store ("
    )


# (value, format, what it holds) the writers refuse.
SCHEMA_REFUSED = {
    "bool-B": (np.array([True, False]), "B", "booleans"),
    "bool-J": (np.array([True, False]), "J", "booleans"),
    "bool-E": (np.array([True, False]), "E", "booleans"),
    "bool-D": (np.array([True, False]), "D", "booleans"),
    "bool-C": (np.array([True, False]), "C", "booleans"),
    "bool-M": (np.array([True, False]), "M", "booleans"),
    "bool-4A": (np.array([True, False]), "4A", "booleans"),
    "bool-PE": (np.array([True, False]), "PE", "booleans"),
    "bool-PJ": (np.array([True, False]), "PJ", "booleans"),
    "booltensor-E": (torch.tensor([True, False]), "E", "booleans"),
    "boolcells-PE": ([np.array([True]), np.array([False, True])], "PE", "booleans"),
    "boolcells-PC": ([np.array([True]), np.array([False, True])], "PC", "booleans"),
    "int-L": (np.array([1, 2], np.int32), "L", "numbers"),
    "uint8-L": (np.array([0, 1], np.uint8), "L", "numbers"),
    "int-8X": (np.array([[1] * 8, [0] * 8], np.int32), "8X", "numbers"),
    "float-L": (np.array([1.5, 2.5]), "L", "numbers"),
    "float-8X": (np.array([[1.5] * 8, [0.0] * 8]), "8X", "numbers"),
    "int-4A": (np.array([1, 2], np.int32), "4A", "numbers"),
    "floattensor-4A": (torch.tensor([1.5, 2.5]), "4A", "numbers"),
    "float-PL": (np.array([1.5, 2.5]), "PL", "numbers"),
    "floatcells-PL": ([np.array([1.5]), np.array([0.0, 2.0])], "PL", "numbers"),
    "text-L": (np.array(["ab", "c"]), "L", "text"),
    "text-8X": (np.array(["ab", "c"]), "8X", "text"),
    "text-B": (np.array(["ab", "c"]), "B", "text"),
    "text-J": (np.array(["ab", "c"]), "J", "text"),
    "text-E": (np.array(["ab", "c"]), "E", "text"),
    "text-D": (np.array(["ab", "c"]), "D", "text"),
    "text-C": (np.array(["ab", "c"]), "C", "text"),
    "text-M": (np.array(["ab", "c"]), "M", "text"),
    "bytes-J": (np.array([b"ab", b"c"]), "J", "text"),
    "mixed-J": ([1, "a"], "J", "text"),
    "complex-E": (np.array([1 + 2j, 3j]), "E", "complex values"),
    "complex-PE": (np.array([1 + 2j, 3j]), "PE", "complex values"),
    "cells-L": (CELLS, "L", "cells of different lengths"),
    "cells-8X": (CELLS, "8X", "cells of different lengths"),
    "cells-B": (CELLS, "B", "cells of different lengths"),
    "cells-J": (CELLS, "J", "cells of different lengths"),
    "cells-E": (CELLS, "E", "cells of different lengths"),
    "cells-D": (CELLS, "D", "cells of different lengths"),
    "cells-C": (CELLS, "C", "cells of different lengths"),
    "cells-M": (CELLS, "M", "cells of different lengths"),
    "cells-4A": (CELLS, "4A", "cells"),
    "cells2-4A": (CELLS2, "4A", "cells"),
    "cells2-2L": (CELLS2, "2L", "numbers"),
    "cells2-16X": (CELLS2, "16X", "numbers"),
}


@pytest.mark.parametrize("how", sorted(WRITERS))
@pytest.mark.parametrize("case", sorted(SCHEMA_REFUSED))
def test_a_schema_format_refuses_values_of_another_kind(tmp_path, how, case):
    value, fmt, what = SCHEMA_REFUSED[case]
    path = tmp_path / "t.fits"
    data = {"x": value, "k": np.array([7, 8], np.int16)}
    with pytest.raises(TypeError, match=_kind_message("x", what, fmt)):
        WRITERS[how](str(path), data, schema={"x": {"format": fmt}})
    assert not path.exists()


def test_the_refusal_keeps_the_types_the_writers_raised(tmp_path):
    path = str(tmp_path / "t.fits")
    with pytest.raises(TypeError) as info:
        table.write(path, {"x": np.array([1, 2])}, schema={"x": {"format": "L"}})
    error = info.value
    assert isinstance(error, (ValueError, RuntimeError, TorchFitsError))
    assert isinstance(error, ValueError) and isinstance(error, RuntimeError)
    assert str(error) == (
        "Column 'x' holds numbers, which its FITS format 'L' cannot store (a "
        "logical (L) column takes booleans); nothing was written"
    )


ASCII_REFUSED = {
    "bool-I5": (np.array([True, False]), "I5", "booleans"),
    "bool-F8.3": (np.array([True, False]), "F8.3", "booleans"),
    "bool-E16.8": (np.array([True, False]), "E16.8", "booleans"),
    "text-I5": (np.array(["ab", "c"]), "I5", "text"),
    "text-F8.3": (np.array(["ab", "c"]), "F8.3", "text"),
    "text-E16.8": (np.array(["ab", "c"]), "E16.8", "text"),
    "text-D24.16": (np.array(["ab", "c"]), "D24.16", "text"),
    "bool-A4": (np.array([True, False]), "A4", "booleans"),
    "int-A4": (np.array([1, 2]), "A4", "numbers"),
    "float-A4": (np.array([1.5, 2.5]), "A4", "numbers"),
}


@pytest.mark.parametrize("how", ["write", "writer"])
@pytest.mark.parametrize("case", sorted(ASCII_REFUSED))
def test_an_ascii_field_refuses_values_of_another_kind(tmp_path, how, case):
    # Text in a number field was written, as a file neither torchfits ("bad
    # string to double convert") nor astropy reads; booleans failed in CFITSIO.
    value, fmt, what = ASCII_REFUSED[case]
    path = tmp_path / "t.fits"
    data = {"x": value, "k": np.array([7, 8], np.int16)}
    with pytest.raises(TypeError, match=_kind_message("x", what, fmt)):
        WRITERS[how](str(path), data, schema={"x": {"format": fmt}}, table_type="ascii")
    assert not path.exists()


@pytest.mark.parametrize("how", ["write", "writer"])
def test_an_ascii_table_refuses_cells(tmp_path, how):
    path = tmp_path / "t.fits"
    with pytest.raises(ValueError, match="'x': ASCII tables have no variable-length"):
        WRITERS[how](
            str(path),
            {"x": CELLS},
            schema={"x": {"format": "F8.3"}},
            table_type="ascii",
        )
    assert not path.exists()


# -- cells of one length under a fixed format ------------------------------------


@pytest.mark.parametrize("how", sorted(WRITERS))
def test_cells_of_the_formats_repeat_are_its_rows(tmp_path, how):
    path = str(tmp_path / "t.fits")
    WRITERS[how](path, {"x": CELLS2}, schema={"x": {"format": "2E"}})
    assert table.read_torch(path)["x"].tolist() == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.parametrize("how", sorted(WRITERS))
@pytest.mark.parametrize("fmt", ["E", "J", "C", "3D"])
def test_cells_of_another_repeat_are_refused(tmp_path, how, fmt):
    # Cells of two values under 'E' were written as rows (NAXIS2 3 for two
    # rows, the other column padded), and under 'C' as complex pairs.
    path = tmp_path / "t.fits"
    data = {"x": CELLS2, "k": np.array([7, 8], np.int16)}
    with pytest.raises(ValueError, match="elements per row but the data has 2"):
        WRITERS[how](str(path), data, schema={"x": {"format": fmt}})
    assert not path.exists()


@pytest.mark.parametrize("how", sorted(WRITERS))
def test_flat_booleans_under_a_multi_bit_format_are_refused(tmp_path, how):
    # CFITSIO said "element count 16 exceeds array size 2".
    path = tmp_path / "t.fits"
    with pytest.raises(ValueError, match="'8X' has 8 bits per row but the data has 1"):
        WRITERS[how](
            str(path), {"x": np.array([True, False])}, schema={"x": {"format": "8X"}}
        )
    assert not path.exists()


def test_uint8_bits_under_a_bit_format_are_written(tmp_path):
    path = str(tmp_path / "t.fits")
    bits = np.array([[1, 0, 1, 0, 0, 0, 0, 1], [0] * 8], np.uint8)
    table.write(path, {"x": bits}, schema={"x": {"format": "8X"}})
    assert table.read_torch(path)["x"].tolist() == bits.astype(bool).tolist()


def test_a_list_of_text_and_numbers_is_text(tmp_path):
    # NumPy's reading of it, as table.write took it in 1.4.0.
    path = str(tmp_path / "t.fits")
    table.write(path, {"x": [1, "a"]}, schema={"x": {"format": "4A"}})
    assert table.read(path)["x"].to_pylist() == ["1", "a"]


# -- variable-length columns ----------------------------------------------------


def _cells(path, name="x"):
    return [cell.tolist() for cell in table.read_torch(path)[name]]


FLAT_FORMS = {
    "numpy": (lambda: np.array([1.5, 2.5]), "PE", [[1.5], [2.5]]),
    "list": (lambda: [1.5, 2.5], "PE", [[1.5], [2.5]]),
    "ints": (lambda: [1, 2], "PJ", [[1], [2]]),
    "tensor": (lambda: torch.tensor([1, 2], dtype=torch.int32), "PJ", [[1], [2]]),
    "none": (lambda: [1.5, None], "PE", [[1.5], []]),
    "masked": (lambda: np.ma.MaskedArray([1.5, 2.5], mask=[0, 1]), "PE", [[1.5], []]),
    "bools": (lambda: np.array([True, False]), "PL", [[True], [False]]),
    "2d": (lambda: np.array([[1.0, 2.0], [3.0, 4.0]]), "PE", [[1.0, 2.0], [3.0, 4.0]]),
}


@pytest.mark.parametrize("how", sorted(WRITERS))
@pytest.mark.parametrize("form", sorted(FLAT_FORMS))
def test_a_value_per_row_is_a_cell_of_one(tmp_path, how, form):
    # A flat array failed with std::bad_cast ("iteration over a 0-d array").
    make, fmt, expected = FLAT_FORMS[form]
    path = str(tmp_path / "t.fits")
    WRITERS[how](path, {"x": make()}, schema={"x": {"format": fmt}})
    assert _cells(path) == expected


def test_a_stream_takes_values_and_cells_in_any_batch(tmp_path):
    path = str(tmp_path / "t.fits")
    with table.writer(path, schema={"x": {"format": "PE"}}) as stream:
        stream.write({"x": np.array([1.5, 2.5], np.float32)})
        stream.write({"x": [np.array([3.0, 4.0], np.float32)]})
        # (A later batch keeps the cells' float32: see the stream rule.)
        stream.write({"x": np.ma.MaskedArray(np.float32([5.0, 0.0]), mask=[0, 1])})
    assert _cells(path) == [[1.5], [2.5], [3.0, 4.0], [5.0], []]
    with table.writer(path, overwrite=True) as stream:
        stream.write(
            {"x": [np.array([1.0, 2.0], np.float32), np.array([3.0], np.float32)]}
        )
        stream.write({"x": np.array([4.0], np.float32)})
    assert _cells(path) == [[1.0, 2.0], [3.0], [4.0]]


STREAM_REFUSED = {
    "booleans after numbers": (
        np.float32([1, 2]),
        np.array([True, False]),
        "booleans",
        "1E",
    ),
    "numbers after booleans": (
        np.array([True, False]),
        np.float64([1, 2]),
        "numbers",
        "1L",
    ),
    "text after numbers": (np.int32([1, 2]), np.array(["ab", "cd"]), "text", "1J"),
    "numbers after text": (np.array(["ab", "cd"]), np.int32([1, 2]), "numbers", "2A"),
    "complex after reals": (
        np.float64([1, 2]),
        np.complex128([1j, 2]),
        "complex values",
        "1D",
    ),
    "booleans after complex": (
        np.complex128([1j, 2]),
        np.array([True, False]),
        "booleans",
        "1M",
    ),
    "boolean cells after vectors": (
        np.float32([[1, 2], [3, 4]]),
        np.array([[True, False], [False, True]]),
        "booleans",
        "2E",
    ),
    "boolean cells after cells": (
        [np.float32([1, 2]), np.float32([3])],
        [np.array([True]), np.array([False, True])],
        "booleans",
        "1PE(2)",
    ),
}


@pytest.mark.parametrize("case", sorted(STREAM_REFUSED))
def test_a_later_batch_holds_values_of_its_columns_kind(tmp_path, case):
    # The first batch lays the column out, as a schema format would: 1.4.0
    # wrote later booleans into a number or cell column as 1 and 0.
    first, later, what, fmt = STREAM_REFUSED[case]
    path = tmp_path / "t.fits"
    with pytest.raises(TypeError, match=_kind_message("x", what, fmt)):
        with table.writer(str(path)) as stream:
            stream.write({"x": first})
            stream.write({"x": later})
    assert not path.exists()


def test_a_later_batch_of_cells_of_the_repeat_is_rows(tmp_path):
    # As under a schema format; 1.4.0 refused them ("batch holds vla values").
    path = str(tmp_path / "t.fits")
    with table.writer(path) as stream:
        stream.write({"v": np.float32([[1, 2], [3, 4]]), "s": np.float32([1, 2])})
        stream.write(
            {
                "v": [np.float32([5, 6]), np.float32([7, 8])],
                "s": [np.float32([3]), np.float32([4])],
            }
        )
    got = table.read(path)
    assert got.column("v").to_pylist() == [[1, 2], [3, 4], [5, 6], [7, 8]]
    assert got.column("s").to_pylist() == [1, 2, 3, 4]


def test_a_2d_tensor_under_a_cell_format_is_cells(tmp_path):
    # Its rows, as a 2-D NumPy array's: it failed with std::bad_cast.
    path = str(tmp_path / "t.fits")
    table.write(
        path,
        {"x": torch.tensor([[1.0, 2.0], [3.0, 4.0]])},
        schema={"x": {"format": "PE"}},
    )
    assert table.read(path).column("x").to_pylist() == [[1, 2], [3, 4]]


def test_a_stream_refuses_booleans_for_a_numeric_cell_column(tmp_path):
    path = tmp_path / "t.fits"
    with pytest.raises(TypeError, match=_kind_message("x", "booleans", "PE")):
        with table.writer(str(path), schema={"x": {"format": "PE"}}) as stream:
            stream.write({"x": [np.array([True]), np.array([False])]})
    assert not path.exists()


def _astropy_cells(path, name="x"):
    fits = pytest.importorskip("astropy.io.fits")
    with fits.open(path) as hdul:
        return [
            [[c.real, c.imag] for c in np.asarray(cell).tolist()]
            for cell in hdul[1].data[name]
        ]


def _same_cells(got, expected):
    assert len(got) == len(expected), (got, expected)
    for g_cell, e_cell in zip(got, expected):
        assert len(g_cell) == len(e_cell), (got, expected)
        for g, e in zip(g_cell, e_cell):
            for gv, ev in zip(g, e):
                assert (math.isnan(gv) and math.isnan(ev)) or gv == ev, (got, expected)


@pytest.mark.parametrize("how", ["write", "writer"])
@pytest.mark.parametrize("fmt", ["PC", "PM"])
def test_real_cells_of_a_complex_cell_column_are_complex(tmp_path, how, fmt):
    # Their bytes were written as complex pairs: [1.5] as an empty cell,
    # [0, nan] as [nan*j]. (torchfits reads no PC / PM column: astropy does.)
    path = str(tmp_path / "t.fits")
    cells = [np.array([1.5]), np.array([0.0, math.nan])]
    WRITERS[how](path, {"x": cells}, schema={"x": {"format": fmt}})
    nan = math.nan
    _same_cells(_astropy_cells(path), [[[1.5, 0.0]], [[0.0, 0.0], [nan, nan]]])
    WRITERS[how](path, {"x": np.array([1.5, 2.5])}, schema={"x": {"format": fmt}})
    _same_cells(_astropy_cells(path), [[[1.5, 0.0]], [[2.5, 0.0]]])


# -- column writes ---------------------------------------------------------------


def _two_rows(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"k": np.array([7, 8], np.int16)})
    return path


COLUMN_REFUSED = {
    "bool-J": (np.array([True, False]), "J", "booleans"),
    "bool-C": (np.array([True, False]), "C", "booleans"),
    "bool-4A": (np.array([True, False]), "4A", "booleans"),
    "bool-PE": (np.array([True, False]), "PE", "booleans"),
    "int-L": (np.array([1, 2], np.int32), "L", "numbers"),
    "int-8X": (np.array([[1] * 8, [0] * 8], np.int32), "8X", "numbers"),
    "int-4A": (np.array([1, 2], np.int32), "4A", "numbers"),
    "int-PL": (np.array([1, 2], np.int32), "PL", "numbers"),
    "float-PL": (np.array([1.5, 2.5]), "PL", "numbers"),
    "text-L": (np.array(["ab", "c"]), "L", "text"),
    "text-J": (np.array(["ab", "c"]), "J", "text"),
    "text-C": (np.array(["ab", "c"]), "C", "text"),
    "text-PE": (np.array(["ab", "c"]), "PE", "text"),
    "text-PL": (["ab", "c"], "PL", "text"),
    "cells-J": (CELLS, "J", "cells of different lengths"),
    "cells-E": (CELLS, "E", "cells of different lengths"),
    "cells-C": (CELLS, "C", "cells of different lengths"),
    "cells-4A": (CELLS, "4A", "cells"),
    "cells2-4A": (CELLS2, "4A", "cells"),
    "floatcells-PL": (CELLS, "PL", "numbers"),
}


@pytest.mark.parametrize("op", ["insert", "replace"])
@pytest.mark.parametrize("case", sorted(COLUMN_REFUSED))
def test_a_column_write_refuses_values_of_another_kind(tmp_path, op, case):
    # Cells under '4A' were written as their text ("[1.]"), numbers and
    # cells under 'PL' as True.
    value, fmt, what = COLUMN_REFUSED[case]
    path = _two_rows(tmp_path)
    before = open(path, "rb").read()
    with pytest.raises(
        TypeError,
        match=_kind_message("x" if op == "insert" else "k", what, fmt.upper()),
    ):
        if op == "insert":
            table.insert_column(path, "x", value, format=fmt)
        else:
            table.replace_column(path, "k", value, format=fmt)
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("form", sorted(FLAT_FORMS))
def test_a_column_write_takes_a_value_per_row_as_a_cell_of_one(tmp_path, form):
    make, fmt, expected = FLAT_FORMS[form]
    path = _two_rows(tmp_path)
    table.insert_column(path, "x", make(), format=fmt)
    assert _cells(path) == expected
    table.replace_column(path, "x", make(), format=fmt)
    assert _cells(path) == expected


def test_a_column_write_of_flat_booleans_under_a_multi_bit_format(tmp_path):
    path = _two_rows(tmp_path)
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match="'8X' has 8 bits per row but the data has 1"):
        table.insert_column(path, "x", np.array([True, False]), format="8X")
    assert open(path, "rb").read() == before


# -- row mutations ---------------------------------------------------------------


def _base(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(
        path,
        {
            "L": np.array([True, False]),
            "X": np.array([[1, 0, 1, 0, 1, 0, 1, 0]] * 2, bool),
            "J": np.array([1, 2], np.int32),
            "E": np.array([1.5, 2.5], np.float32),
            "V": np.array([[1, 2], [3, 4]], np.float32),
            "C": np.array([1j, 2j], np.complex64),
            "A": np.array(["ab", "cd"]),
            "PE": [np.array([1.0], np.float32), np.array([2.0, 3.0], np.float32)],
            "PL": [np.array([True]), np.array([False, True])],
        },
        schema={"X": {"format": "8X"}},
    )
    return path


ROWS_REFUSED = {
    "L-int": ("L", [5], "numbers"),
    "L-float": ("L", [5.5], "numbers"),
    "L-text": ("L", ["zz"], "text"),
    "L-cell": ("L", [np.array([9.0, 8.0])], "numbers"),
    "X-int": ("X", [5], "numbers"),
    "X-text": ("X", ["zz"], "text"),
    "X-cell": ("X", [np.array([9.0] * 8)], "numbers"),
    "J-bool": ("J", [True], "booleans"),
    "J-text": ("J", ["zz"], "text"),
    "J-boolcell": ("J", [np.array([True, False])], "booleans"),
    "E-bool": ("E", [True], "booleans"),
    "E-text": ("E", ["zz"], "text"),
    "V-boolcell": ("V", [np.array([True, False])], "booleans"),
    "V-text": ("V", ["zz"], "text"),
    "C-bool": ("C", [True], "booleans"),
    "C-text": ("C", ["zz"], "text"),
    "A-bool": ("A", [True], "booleans"),
    "A-int": ("A", [5], "numbers"),
    "A-float": ("A", [5.5], "numbers"),
    "A-cell": ("A", [np.array([9.0, 8.0])], "cells"),
    "PE-bool": ("PE", [True], "booleans"),
    "PE-text": ("PE", ["zz"], "text"),
    "PE-boolcell": ("PE", [np.array([True, False])], "booleans"),
    "PL-int": ("PL", [5], "numbers"),
    "PL-float": ("PL", [5.5], "numbers"),
    "PL-text": ("PL", ["zz"], "text"),
    "PL-cell": ("PL", [np.array([9.0, 8.0])], "numbers"),
}
_FORMATS = {
    "L": "1L",
    "X": "8X",
    "J": "1J",
    "E": "1E",
    "V": "2E",
    "C": "1C",
    "A": "2A",
    "PE": "1PE(2)",
    "PL": "1PL(2)",
}


@pytest.mark.parametrize("op", ["append", "insert", "update"])
@pytest.mark.parametrize("case", sorted(ROWS_REFUSED))
def test_a_row_mutation_refuses_values_of_another_kind(tmp_path, op, case):
    # A character column took them as their text (True as "Tr"), a
    # variable-length logical one as True, a complex one booleans as 1+0j
    # and a variable-length numeric one as 1.0 and 0.0.
    col, value, what = ROWS_REFUSED[case]
    path = _base(tmp_path)
    before = open(path, "rb").read()
    with pytest.raises(TypeError, match=_kind_message(col, what, _FORMATS[col])):
        if op == "append":
            table.append_rows(path, {col: value})
        elif op == "insert":
            table.insert_rows(path, {col: value}, row=1)
        else:
            table.update_rows(path, {col: value}, row_slice=(0, 1))
    assert open(path, "rb").read() == before


ROWS_TAKEN = {
    "PE-number": ("PE", [5], [5.0]),
    "PE-array": ("PE", np.array([5.5], np.float32), [5.5]),
    "PE-2d": ("PE", np.array([[9.0, 8.0]], np.float32), [9.0, 8.0]),
    "PE-tensor": ("PE", torch.tensor([6.5]), [6.5]),
    "PL-array": ("PL", np.array([True]), [True]),
    "C-number": ("C", [5], 5 + 0j),
    "A-text": ("A", ["zz"], "zz"),
    "L-bool": ("L", [True], True),
}


@pytest.mark.parametrize("case", sorted(ROWS_TAKEN))
def test_a_row_mutation_takes_values_of_its_columns_kind(tmp_path, case):
    col, value, expected = ROWS_TAKEN[case]
    path = _base(tmp_path)
    table.update_rows(path, {col: value}, row_slice=(0, 1))
    if col == "A":
        got = table.read(path, columns=[col])[col].to_pylist()[0]
    else:
        got = table.read_torch(path, columns=[col])[col][0]
        got = got.item() if getattr(got, "ndim", 1) == 0 else got.tolist()
    assert got == expected
    table.append_rows(path, {col: value})
    assert torchfits.read_header(path, hdu=1)["NAXIS2"] == 3
