"""Every table writer writes a null cell as its column's null.

A cell is null when the input marks it: a masked element (a NumPy masked
array, an astropy ``MaskedColumn``), ``None`` or ``pandas.NA`` among the
values, a null of a pandas, polars or Arrow column, a NaN among strings (how
pandas marks a missing one), and a NaN written to an integer column. The
null of its column (FITS 4.0 sec. 7.3) is:

- NaN in a floating-point or complex column;
- the logical null, byte 0, in a logical column;
- blanks in a string column;
- in an integer column (``B``/``I``/``J``/``K``), its ``TNULLn``, stored as
  is: the schema's ``tnull`` (a column rewrite's ``tnull=``), else the
  table's card. Without one, ``table.write`` writes a column whose values
  float64 holds as float64 with NaN, as it always wrote an Arrow integer
  column with nulls, and picks a ``TNULLn`` for any other; ``table.writer``
  picks one; a row mutation or a column rewrite raises ``ValueError`` and
  writes nothing.

An infinity has no integer form and is refused. The row mutations and the
column rewrites write booleans, with nulls or without, only to a logical or
bit column (``TypeError`` for any other, before anything is written), and
``table.writer`` refuses boolean nulls in a later batch for an integer
column. Only an integer column has a
``TNULLn``: one given for a floating-point column is refused, and one in a
file is ignored by ``table.read`` (as CFITSIO and astropy ignore it) and
dropped by a rewrite.

torchfits 1.4.0 wrote a masked element as its value and a ``pandas.NA``
among strings as the text '<NA>'; it stored a NaN for an integer column as
CFITSIO converts it (-2147483648 in a ``J`` column) and rounded an int64
column with nulls past 2**53; its row mutations refused ``None`` and Arrow
nulls, took a pandas Series for a string column as one row and refused a
DataFrame; it refused booleans for a numeric column with an opaque
``RuntimeError`` ('not a logical (L) column'), and its ``table.writer``
wrote a later batch's masked booleans as 1; and its ``table.read`` returned
a float equal to a ``TNULLn`` card as null.
"""

from __future__ import annotations

import math
import os
import shutil
import warnings

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
import torchfits.table as table

pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")
fits = pytest.importorskip("astropy.io.fits")


def _values(path, name="a"):
    return table.read(str(path), hdu=1).column(name).to_pylist()


def _card(path, key):
    return torchfits.read_header(str(path), hdu=1).get(key)


def _data_unit(path):
    """HDU 1's data unit, as stored."""
    with fits.open(path) as hdul:
        start = hdul[1]._data_offset
        size = hdul[1].header["NAXIS1"] * hdul[1].header["NAXIS2"]
    with open(path, "rb") as handle:
        return handle.read()[start : start + size]


def _same(got, expected):
    assert len(got) == len(expected), (got, expected)
    for g, e in zip(got, expected):
        if isinstance(e, float) and math.isnan(e):
            assert isinstance(g, float) and math.isnan(g), (got, expected)
        else:
            assert g == e, (got, expected)


def _ascii_card(key, value):
    return f"{key:<8}= {value:>20}".ljust(80).encode()


def _ascii_table(path, tnull):
    """An ASCII table of one ``I6`` column ``a`` holding 1 and 2, with the
    TNULL1 card *tnull* (its text) unless None."""
    cards = [
        _ascii_card("XTENSION", "'TABLE   '"),
        _ascii_card("BITPIX", "8"),
        _ascii_card("NAXIS", "2"),
        _ascii_card("NAXIS1", "6"),
        _ascii_card("NAXIS2", "2"),
        _ascii_card("PCOUNT", "0"),
        _ascii_card("GCOUNT", "1"),
        _ascii_card("TFIELDS", "1"),
        _ascii_card("TTYPE1", "'a'"),
        _ascii_card("TBCOL1", "1"),
        _ascii_card("TFORM1", "'I6'"),
    ]
    if tnull is not None:
        cards.append(_ascii_card("TNULL1", tnull))
    primary = b"".join(
        [
            _ascii_card("SIMPLE", "T"),
            _ascii_card("BITPIX", "8"),
            _ascii_card("NAXIS", "0"),
        ]
    )
    with open(path, "wb") as f:
        f.write((primary + b"END".ljust(80)).ljust(2880, b" "))
        f.write((b"".join(cards) + b"END".ljust(80)).ljust(2880, b" "))
        f.write(b"     1     2".ljust(2880, b" "))
    return str(path)


# -- the one-shot writers and table.writer ----------------------------------


def _marked(form):
    """Columns f (float), b (bool), s (str) and i (int32), each with a null
    first cell, in input *form*."""
    if form == "masked":
        return {
            "f": np.ma.MaskedArray([0.0, 1.5], mask=[1, 0]),
            "b": np.ma.MaskedArray([True, True], mask=[1, 0]),
            "s": np.ma.MaskedArray(np.array(["xy", "zz"]), mask=[1, 0]),
            "i": np.ma.MaskedArray(np.array([0, 5], np.int32), mask=[1, 0]),
        }
    if form == "none":
        return {"f": [None, 1.5], "b": [None, True], "s": [None, "zz"], "i": [None, 5]}
    if form == "arrow":
        return pa.table(
            {
                "f": pa.array([None, 1.5]),
                "b": pa.array([None, True]),
                "s": pa.array([None, "zz"]),
                "i": pa.array([None, 5], pa.int32()),
            }
        )
    if form == "pandas":
        return pd.DataFrame(
            {
                "f": pd.Series([None, 1.5], dtype="Float64"),
                "b": pd.Series([None, True], dtype="boolean"),
                "s": pd.Series([None, "zz"], dtype="string"),
                "i": pd.Series([None, 5], dtype="Int32"),
            }
        )
    if form == "polars":
        return pl.DataFrame(
            {
                "f": pl.Series([None, 1.5]),
                "b": pl.Series([None, True], dtype=pl.Boolean),
                "s": pl.Series([None, "zz"]),
                "i": pl.Series([None, 5], dtype=pl.Int32),
            }
        )
    assert form == "astropy"
    from astropy.table import MaskedColumn, Table

    return Table(
        {
            "f": MaskedColumn([0.0, 1.5], mask=[1, 0]),
            "b": MaskedColumn([True, True], mask=[1, 0]),
            "s": MaskedColumn(["xy", "zz"], mask=[1, 0]),
            "i": MaskedColumn(np.array([0, 5], np.int32), mask=[1, 0]),
        }
    )


def _write(writer, path, data, schema=None):
    if writer == "table.write":
        table.write(path, data, schema=schema)
    elif writer == "torchfits.write":
        torchfits.write(path, data)
    elif writer == "HDUList":
        hdus = [torchfits.TensorHDU(torch.zeros(1)), torchfits.TableHDU(data)]
        torchfits.write(path, torchfits.HDUList(hdus))
    else:
        with table.writer(path, schema=schema) as w:
            w.write(data)


@pytest.mark.parametrize(
    "form", ["masked", "none", "arrow", "pandas", "polars", "astropy"]
)
@pytest.mark.parametrize("writer", ["table.write", "torchfits.write", "writer"])
def test_every_writer_writes_marked_cells_as_nulls(tmp_path, writer, form):
    path = str(tmp_path / "t.fits")
    _write(writer, path, _marked(form))
    _same(_values(path, "f"), [float("nan"), 1.5])
    assert _values(path, "s") == ["", "zz"]
    with fits.open(path) as hdul:
        assert hdul[1].data.base["b"].view(np.uint8)[0] == 0  # the logical null
    if writer == "writer":
        # table.writer keeps the integers under a TNULLn it picks.
        assert _values(path, "i") == [None, 5]
        assert _card(path, "TNULL4") is not None
    else:
        # float64 holds them: a float column, as an Arrow column always was.
        _same(_values(path, "i"), [float("nan"), 5.0])
        assert _card(path, "TFORM4") == "1D"


def test_an_hdu_list_writes_marked_cells_as_nulls(tmp_path):
    path = str(tmp_path / "t.fits")
    data = _marked("masked")
    data["n"] = ["a", pd.NA]
    _write("HDUList", path, data)
    _same(_values(path, "f"), [float("nan"), 1.5])
    _same(_values(path, "i"), [float("nan"), 5.0])
    assert _values(path, "s") == ["", "zz"]
    assert _values(path, "n") == ["a", ""]
    with fits.open(path) as hdul:
        assert hdul[1].data.base["b"].view(np.uint8)[0] == 0


@pytest.mark.parametrize("writer", ["table.write", "writer"])
def test_an_integer_column_keeps_its_integers_under_the_schema_tnull(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    data = {"a": np.ma.MaskedArray(np.array([0, 5], np.int32), mask=[1, 0])}
    _write(writer, path, data, schema={"a": {"tnull": -9}})
    assert _values(path) == [None, 5]
    assert (_card(path, "TFORM1"), _card(path, "TNULL1")) == ("1J", -9)


@pytest.mark.parametrize(
    "data",
    [
        {"a": np.ma.MaskedArray(np.array([0, 2**60 + 1], np.int64), mask=[1, 0])},
        pa.table({"a": pa.array([None, 2**60 + 1], pa.int64())}),
        {"a": [None, 2**60 + 1]},
    ],
    ids=["masked", "arrow", "none"],
)
@pytest.mark.parametrize("writer", ["table.write", "torchfits.write"])
def test_int64_values_past_2_53_with_nulls_are_not_rounded(tmp_path, writer, data):
    path = str(tmp_path / "t.fits")
    _write(writer, path, data)
    assert _values(path) == [None, 2**60 + 1]
    assert (_card(path, "TFORM1"), _card(path, "TNULL1")) == ("1K", -(2**63))


@pytest.mark.parametrize(
    ("values", "schema", "expected", "tnull"),
    [
        (np.array([np.nan, 5.0]), {"format": "J", "tnull": -7}, [None, 5], -7),
        (np.array([np.nan, 5.0]), {"format": "J"}, [None, 5], -(2**31)),
        (np.array([np.nan, 5.0]), {"format": "K", "tnull": -7}, [None, 5], -7),
        (
            torch.tensor([float("nan"), 5.0]),
            {"format": "J", "tnull": -7},
            [None, 5],
            -7,
        ),
        (
            np.ma.MaskedArray([0.0, 5.0], mask=[1, 0]),
            {"format": "J", "tnull": -7},
            [None, 5],
            -7,
        ),
    ],
    ids=["J-tnull", "J-picked", "K-tnull", "tensor", "masked"],
)
@pytest.mark.parametrize("writer", ["table.write", "writer"])
def test_nan_written_to_an_integer_format_is_its_tnull(
    tmp_path, writer, values, schema, expected, tnull
):
    path = str(tmp_path / "t.fits")
    _write(writer, path, {"a": values}, schema={"a": schema})
    assert _values(path) == expected
    assert _card(path, "TNULL1") == tnull
    with fits.open(path) as hdul:  # astropy reads the null too
        assert np.ma.getmaskarray(hdul[1].data["a"]).tolist() == [False, False]
        assert hdul[1].data.base["a"][0] == tnull


@pytest.mark.parametrize("writer", ["table.write", "writer"])
def test_an_infinity_for_an_integer_format_is_refused(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    with pytest.raises(ValueError, match="infinite values cannot be stored"):
        _write(
            writer, path, {"a": np.array([np.inf, 5.0])}, schema={"a": {"format": "J"}}
        )
    assert not os.path.exists(path)


@pytest.mark.parametrize(
    ("values", "schema"),
    [
        (np.array([np.nan, 5.0]), {"tnull": -7}),
        (np.array([np.nan, 5.0], np.float32), {"null": -7}),
        (np.array([1, 5]), {"format": "E", "tnull": -7}),
    ],
    ids=["float64", "float32", "format-E"],
)
@pytest.mark.parametrize("writer", ["table.write", "writer"])
def test_a_tnull_for_a_floating_point_column_is_refused(
    tmp_path, writer, values, schema
):
    path = str(tmp_path / "t.fits")
    with pytest.raises(ValueError, match="only an integer column has a TNULL"):
        _write(writer, path, {"a": values}, schema={"a": schema})
    assert not os.path.exists(path)


def test_the_writer_keeps_its_picked_tnull_and_refuses_a_batch_holding_it(tmp_path):
    path = str(tmp_path / "t.fits")
    with table.writer(path, schema={"a": {"format": "J"}}) as w:
        w.write({"a": np.array([np.nan, 5.0])})
        w.write({"a": np.array([6.0, np.nan])})
    assert _values(path) == [None, 5, 6, None]
    assert _card(path, "TNULL1") == -(2**31)
    with pytest.raises(ValueError):
        with table.writer(path, schema={"a": {"format": "J"}}, overwrite=True) as w:
            w.write({"a": np.array([np.nan, 5.0])})
            w.write({"a": np.array([-2147483648.0, 1.0])})


# -- append_rows, insert_rows, update_rows -----------------------------------


def _scaled_with_tnull(path):
    """A ``J`` column, TSCAL 2 / TZERO 100 and TNULL -1, holding 10 and 20."""
    column = fits.Column(
        name="a", format="J", array=np.array([-45, -40], np.int32), null=-1
    )
    fits.BinTableHDU.from_columns([column]).writeto(path)
    fits.setval(path, "TSCAL1", value=2.0, ext=1)
    fits.setval(path, "TZERO1", value=100.0, ext=1)
    return str(path)


def _base(tmp_path, kind):
    path = str(tmp_path / f"{kind}.fits")
    if kind == "J-tnull":
        table.write(
            path, {"a": np.array([1, 2], np.int32)}, schema={"a": {"tnull": -9}}
        )
    elif kind == "J":
        table.write(path, {"a": np.array([1, 2], np.int32)})
    elif kind == "D":
        table.write(path, {"a": np.array([1.0, 2.0])})
    elif kind == "uint16-tnull":
        table.write(
            path, {"a": np.array([1, 2], np.uint16)}, schema={"a": {"tnull": 7}}
        )
    elif kind == "K-tnull":
        table.write(
            path, {"a": np.array([1, 2], np.int64)}, schema={"a": {"tnull": -(2**63)}}
        )
    elif kind == "J-scaled-tnull":
        _scaled_with_tnull(path)
    elif kind == "ascii-tnull":
        _ascii_table(path, "'NULL'")
    else:
        assert kind == "ascii"
        _ascii_table(path, None)
    return path


def _rows(form, value=6):
    if form == "none":
        return {"a": [None, value]}
    if form == "masked":
        return {"a": np.ma.MaskedArray(np.array([0, value], np.int64), mask=[1, 0])}
    if form == "arrow":
        return pa.table({"a": pa.array([None, value], pa.int64())})
    if form == "arrow-array":
        return {
            "a": pa.chunked_array([pa.array([None], pa.int64()), pa.array([value])])
        }
    if form == "pandas":
        return {"a": pd.Series([None, value], dtype="Int64")}
    if form == "polars":
        return {"a": pl.Series([None, value], dtype=pl.Int64)}
    assert form == "nan"
    return {"a": np.array([np.nan, float(value)])}


def _mutate(op, path, rows):
    """The two cells *op* wrote."""
    if op == "append":
        table.append_rows(path, rows)
        return _values(path)[-2:]
    if op == "update":
        table.update_rows(path, rows, (0, 2))
        return _values(path)[:2]
    table.insert_rows(path, rows, row=1)
    return _values(path)[1:3]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("J-tnull", [None, 6]),
        ("uint16-tnull", [None, 6]),
        ("K-tnull", [None, 6]),
        ("J-scaled-tnull", [None, 6.0]),
        ("D", [float("nan"), 6.0]),
        ("ascii-tnull", [None, 6]),
    ],
)
@pytest.mark.parametrize(
    "form", ["none", "masked", "arrow", "arrow-array", "pandas", "polars", "nan"]
)
@pytest.mark.parametrize("op", ["append", "update", "insert"])
def test_row_writes_store_marked_cells_as_the_columns_null(
    tmp_path, op, form, kind, expected
):
    path = _base(tmp_path, kind)
    _same(_mutate(op, path, _rows(form)), expected)
    if kind == "J-scaled-tnull":
        with fits.open(path) as hdul:  # the TNULL, stored as is
            stored = hdul[1].data.base["a"].tolist()
        assert -1 in stored


@pytest.mark.parametrize(
    ("kind", "match"),
    [("J", "has no TNULL"), ("ascii", "TNULLn")],
)
@pytest.mark.parametrize("form", ["none", "masked", "arrow", "nan"])
@pytest.mark.parametrize("op", ["append", "update", "insert"])
def test_row_writes_refuse_nulls_a_column_has_no_null_for(
    tmp_path, op, form, kind, match
):
    path = _base(tmp_path, kind)
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match=match):
        _mutate(op, path, _rows(form))
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("kind", ["J-tnull", "J-scaled-tnull", "ascii-tnull"])
@pytest.mark.parametrize("op", ["append", "update", "insert"])
def test_row_writes_refuse_an_infinity_for_an_integer_column(tmp_path, op, kind):
    path = _base(tmp_path, kind)
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match="infinite"):
        _mutate(op, path, {"a": np.array([np.inf, 6.0])})
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("form", ["none", "masked", "arrow"])
@pytest.mark.parametrize("op", ["append", "update", "insert"])
def test_row_writes_keep_int64_values_past_2_53_beside_nulls(tmp_path, op, form):
    path = _base(tmp_path, "K-tnull")
    assert _mutate(op, path, _rows(form, value=2**60 + 1)) == [None, 2**60 + 1]


@pytest.mark.parametrize(
    "rows",
    [
        pa.table({"v": pa.array([[1, None], None], type=pa.list_(pa.int32(), 2))}),
        {"v": np.ma.MaskedArray([[1, 2], [3, 4]], mask=[[0, 1], [1, 1]])},
    ],
    ids=["arrow-fixed-size-list", "masked-2d"],
)
def test_row_writes_store_null_vector_elements_as_the_tnull(tmp_path, rows):
    path = str(tmp_path / "v.fits")
    table.write(
        path, {"v": np.array([[1, 2], [3, 4]], np.int32)}, schema={"v": {"tnull": -9}}
    )
    table.append_rows(path, rows)
    assert table.read(path).column("v").to_pylist()[-2:] == [[1, None], [None, None]]


@pytest.mark.parametrize(
    "value",
    [
        np.ma.MaskedArray([True, True], mask=[1, 0]),
        [None, True],
        pa.array([None, True]),
        pd.Series([None, True], dtype="boolean"),
        pl.Series([None, True], dtype=pl.Boolean),
    ],
    ids=["masked", "none", "arrow", "pandas", "polars"],
)
def test_row_writes_store_boolean_nulls_as_the_logical_null(tmp_path, value):
    path = str(tmp_path / "l.fits")
    table.write(path, {"f": np.array([True, False])})
    table.append_rows(path, {"f": value})
    assert _data_unit(path) == b"TF\0T"


@pytest.mark.parametrize(
    "value",
    [
        np.ma.MaskedArray(np.array(["xy", "zz"]), mask=[0, 1]),
        ["xy", None],
        ["xy", pd.NA],
        ["xy", float("nan")],
        np.array(["xy", np.nan], dtype=object),
        pa.array(["xy", None]),
        pd.Series(["xy", None], dtype="string"),
        pd.Series(["xy", None]),
        pl.Series(["xy", None]),
    ],
    ids=[
        "masked",
        "none",
        "pandas-NA",
        "nan",
        "object-array",
        "arrow",
        "pandas-string",
        "pandas-default",
        "polars",
    ],
)
@pytest.mark.parametrize("op", ["append", "update", "insert"])
def test_row_writes_store_string_nulls_as_blanks(tmp_path, op, value):
    path = str(tmp_path / "s.fits")
    table.write(path, {"a": np.array(["ab", "cd"])})
    assert _mutate(op, path, {"a": value}) == ["xy", ""]


@pytest.mark.parametrize(
    "rows",
    [
        pd.DataFrame({"s": pd.Series(["a", None], dtype="string"), "i": [1, 2]}),
        pl.DataFrame({"s": ["a", None], "i": [1, 2]}),
        {"s": pd.Series(["a", "b"]), "i": pd.Series([1, 2])},
    ],
    ids=["pandas-frame", "polars-frame", "pandas-series"],
)
def test_row_writes_take_dataframes_and_series(tmp_path, rows):
    path = str(tmp_path / "f.fits")
    table.write(path, {"s": np.array(["zz"]), "i": np.array([0], np.int32)})
    table.append_rows(path, rows)
    assert table.read(path).column("i").to_pylist() == [0, 1, 2]
    assert table.read(path).column("s").to_pylist()[:2] == ["zz", "a"]


@pytest.mark.parametrize("op", ["append", "update", "insert"])
def test_a_row_write_warning_points_at_the_caller(tmp_path, op):
    path = _base(tmp_path, "J-tnull")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _mutate(op, path, {"a": np.array([1.5, np.nan])})
    assert [os.path.basename(w.filename) for w in caught] == [
        os.path.basename(__file__)
    ]


@pytest.mark.parametrize(
    "value",
    [
        np.array([True, False]),
        torch.tensor([True, False]),
        [True, False],
        np.ma.MaskedArray([True, True], mask=[1, 0]),
        [None, True],
        pd.Series([None, True], dtype="boolean"),
        pl.Series([None, True], dtype=pl.Boolean),
        pa.array([None, True]),
    ],
    ids=["bool", "tensor", "list", "masked", "none", "pandas", "polars", "arrow"],
)
@pytest.mark.parametrize("op", ["append", "update", "insert", "replace"])
def test_booleans_are_written_only_to_logical_and_bit_columns(tmp_path, op, value):
    path = _base(tmp_path, "J-tnull")
    before = open(path, "rb").read()
    with pytest.raises(TypeError, match=r"only to a logical \(L\) or bit \(X\)"):
        if op == "replace":
            table.replace_column(path, "a", value)
        else:
            _mutate(op, path, {"a": value})
    assert open(path, "rb").read() == before


def test_insert_column_refuses_booleans_for_a_numeric_format(tmp_path):
    path = _base(tmp_path, "J")
    before = open(path, "rb").read()
    with pytest.raises(TypeError, match="only to a logical"):
        table.insert_column(path, "b", np.array([True, False]), format="J")
    assert open(path, "rb").read() == before
    table.insert_column(path, "b", np.array([True, False]), format="X")
    assert _values(path, "b") == [True, False]


def test_the_writer_refuses_masked_booleans_in_a_later_batch_for_integers(tmp_path):
    # Booleans, masked or not, are no integers: 1.4.0 wrote them as 1.
    path = str(tmp_path / "t.fits")
    with pytest.raises(TypeError, match="'a' holds booleans, which its FITS format"):
        with table.writer(path) as w:
            w.write({"a": np.array([1, 2], np.int32)})
            w.write({"a": np.ma.MaskedArray([True, True], mask=[1, 0])})
    assert not os.path.exists(path)


# -- insert_column, replace_column -------------------------------------------

COLUMN_INPUTS = {
    "none": [None, 6],
    "masked": np.ma.MaskedArray(np.array([0, 6], np.int64), mask=[1, 0]),
    "arrow": pa.chunked_array([pa.array([None, 6], pa.int64())]),
    "pandas": pd.Series([None, 6], dtype="Int64"),
    "nan": np.array([np.nan, 6.0]),
}


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("J-tnull", [None, 6]),
        ("uint16-tnull", [None, 6]),
        ("J-scaled-tnull", [None, 6.0]),
        ("D", [float("nan"), 6.0]),
        ("ascii-tnull", [None, 6]),
    ],
)
@pytest.mark.parametrize("form", list(COLUMN_INPUTS))
def test_replace_column_stores_marked_cells_as_the_columns_null(
    tmp_path, form, kind, expected
):
    path = _base(tmp_path, kind)
    table.replace_column(path, "a", COLUMN_INPUTS[form])
    _same(_values(path), expected)


@pytest.mark.parametrize("form", ["none", "masked", "arrow", "pandas"])
def test_insert_column_stores_marked_cells_under_its_tnull(tmp_path, form):
    path = _base(tmp_path, "J")
    table.insert_column(path, "b", COLUMN_INPUTS[form], tnull=-7)
    assert _values(path, "b") == [None, 6]
    assert (_card(path, "TFORM2"), _card(path, "TNULL2")) == ("1K", -7)


@pytest.mark.parametrize("form", ["none", "masked", "arrow"])
def test_insert_column_without_a_tnull_writes_a_float_column(tmp_path, form):
    path = _base(tmp_path, "J")
    table.insert_column(path, "b", COLUMN_INPUTS[form])
    _same(_values(path, "b"), [float("nan"), 6.0])
    assert _card(path, "TFORM2") == "1D"


@pytest.mark.parametrize(
    ("values", "kwargs", "expected", "cards"),
    [
        ([None, 2**60 + 1], {"tnull": -1}, [None, 2**60 + 1], {"TFORM2": "1K"}),
        (
            np.array([np.nan, 5.0]),
            {"format": "J", "tnull": -3},
            [None, 5],
            {"TNULL2": -3},
        ),
        ([None, None], {"format": "J", "tnull": -1}, [None, None], {"TNULL2": -1}),
        (
            np.ma.MaskedArray([[1, 2], [3, 4]], mask=[[0, 1], [0, 0]]),
            {"tnull": -1},
            [[1, None], [3, 4]],
            {"TFORM2": "2K"},
        ),
        (np.ma.MaskedArray([0, 5], mask=[1, 0]), {"format": "E"}, [math.nan, 5.0], {}),
    ],
    ids=["past-2-53", "nan-format-J", "all-null", "vector", "format-E"],
)
def test_insert_column_nulls(tmp_path, values, kwargs, expected, cards):
    path = _base(tmp_path, "J")
    table.insert_column(path, "b", values, **kwargs)
    got = _values(path, "b")
    if kwargs.get("format") == "E":
        _same(got, [float("nan"), 5.0])
    else:
        assert got == expected
    for key, value in cards.items():
        assert _card(path, key) == value


def test_insert_column_keeps_the_shape_of_masked_nd_cells(tmp_path):
    path = _base(tmp_path, "J")
    values = np.ma.MaskedArray(
        np.arange(8).reshape(2, 2, 2), mask=np.eye(2, dtype=bool)[None].repeat(2, 0)
    )
    table.insert_column(path, "b", values, tnull=-1)
    assert _card(path, "TDIM2") == "(2,2)"
    cells = table.read(path, shape_cells=True).column("b").to_pylist()
    assert cells == [[[None, 1], [2, None]], [[None, 5], [6, None]]]


@pytest.mark.parametrize(
    ("kind", "op", "values", "kwargs", "match"),
    [
        ("J", "replace", [None, 6], {}, "pass tnull="),
        ("J", "insert", np.array([np.nan, 5.0]), {"format": "J"}, "no TNULL"),
        ("J-tnull", "replace", np.array([np.inf, 6.0]), {}, "infinite"),
        ("J", "insert", np.array([1.0, 2.0]), {"tnull": -1}, "takes no TNULL"),
        (
            "D",
            "replace",
            np.array([1.5, 2.0]),
            {"format": "D", "tnull": -1},
            "takes no TNULL",
        ),
        ("J", "replace", [None, 5], {"format": "I", "tnull": 2**40}, "outside"),
        ("ascii", "replace", np.ma.MaskedArray([0, 5], mask=[1, 0]), {}, "TNULLn"),
    ],
    ids=[
        "no-tnull",
        "nan-format-J-no-tnull",
        "infinity",
        "tnull-for-floats",
        "tnull-for-format-D",
        "tnull-out-of-range",
        "ascii-replace",
    ],
)
def test_column_rewrites_refuse_nulls_they_cannot_store(
    tmp_path, kind, op, values, kwargs, match
):
    path = _base(tmp_path, kind)
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match=match):
        if op == "replace":
            table.replace_column(path, "a", values, **kwargs)
        else:
            table.insert_column(path, "b", values, **kwargs)
    assert open(path, "rb").read() == before


@pytest.mark.parametrize(
    ("kind", "values", "expected"),
    [
        ("J", [None, 2**60 + 1], [None, 2**60 + 1]),
        ("ascii", np.ma.MaskedArray([0, 5], mask=[1, 0]), [None, 5]),
    ],
    ids=["past-2-53", "ascii"],
)
def test_insert_column_stores_nulls_under_the_tnull_table_write_picks(
    tmp_path, kind, values, expected
):
    # Integers with nulls that float64 does not hold, and any in an ASCII
    # table: table.write stores them under a TNULL it picks, and so does
    # insert_column (it refused them before).
    path = _base(tmp_path, kind)
    table.insert_column(path, "b", values)
    assert _values(path, "b") == expected


@pytest.mark.parametrize("op", ["replace", "insert"])
def test_ascii_column_rewrites_take_a_tnull(tmp_path, op):
    path = _base(tmp_path, "ascii")
    values = np.ma.MaskedArray([0, 5], mask=[1, 0])
    if op == "replace":
        table.replace_column(path, "a", values, tnull="*")
        assert _values(path) == [None, 5]
    else:
        table.insert_column(path, "b", values, tnull="NULL")
        assert _values(path, "b") == [None, 5]


@pytest.mark.parametrize("op", ["replace", "insert"])
def test_column_rewrites_store_boolean_and_string_nulls(tmp_path, op):
    path = str(tmp_path / "t.fits")
    table.write(path, {"f": np.array([True, False]), "s": np.array(["ab", "cd"])})
    flags = np.ma.MaskedArray([True, True], mask=[1, 0])
    text = pd.Series(["xy", None], dtype="string")
    if op == "replace":
        table.replace_column(path, "f", flags)
        table.replace_column(path, "s", text)
        assert _data_unit(path)[0:1] == b"\0"
        assert _values(path, "s") == ["xy", ""]
    else:
        table.insert_column(path, "g", flags, index=0)
        table.insert_column(path, "t", pa.array(["xy", None]))
        assert _data_unit(path)[0:1] == b"\0"
        assert _values(path, "t") == ["xy", ""]


# -- a TNULLn on a column that is not an integer one ------------------------


def _float_column_with_tnull(path):
    column = fits.Column(name="a", format="D", array=np.array([-1.0, 2.0, np.nan]))
    fits.BinTableHDU.from_columns([column]).writeto(path)
    fits.setval(path, "TNULL1", value=-1, ext=1)
    return str(path)


def test_table_read_ignores_a_floating_point_columns_tnull(tmp_path):
    path = _float_column_with_tnull(tmp_path / "f.fits")
    _same(_values(path), [-1.0, 2.0, float("nan")])
    assert table.read_torch(path)["a"][0].item() == -1.0


def test_a_rewrite_drops_a_floating_point_columns_tnull(tmp_path):
    path = _float_column_with_tnull(tmp_path / "f.fits")
    table.insert_column(path, "b", np.array([1, 2, 3], np.int16))
    assert _card(path, "TNULL1") is None
    _same(_values(path), [-1.0, 2.0, float("nan")])


def test_a_copy_keeps_the_float_value_the_tnull_named(tmp_path):
    source = _float_column_with_tnull(tmp_path / "f.fits")
    target = str(tmp_path / "copy.fits")
    shutil.copy(source, target)
    header = torchfits.read_header(source, hdu=1)
    table.write(target, table.read(source), header=header, overwrite=True)
    assert _card(target, "TNULL1") is None
    _same(_values(target), [-1.0, 2.0, float("nan")])


def _nullable_ints(form, values, mask):
    """An integer column holding *values*, null where *mask*, in *form*."""
    present = [None if m else v for v, m in zip(values, mask)]
    if form == "masked":
        return {"a": np.ma.MaskedArray(np.array(values, np.int64), mask=mask)}
    if form == "none":
        return {"a": present}
    if form == "arrow":
        return pa.table({"a": pa.array(present, pa.int64())})
    if form == "pandas":
        return pd.DataFrame({"a": pd.array(present, dtype="Int64")})
    assert form == "polars"
    return pl.DataFrame({"a": pl.Series(present, dtype=pl.Int64)})


@pytest.mark.parametrize("big", [False, True], ids=["small", "past-2**53"])
@pytest.mark.parametrize("form", ["masked", "none", "arrow", "pandas", "polars"])
@pytest.mark.parametrize("fmt", ["E", "D"])
@pytest.mark.parametrize("writer", ["table.write", "writer"])
def test_integer_nulls_under_a_floating_point_format_are_nan(
    tmp_path, writer, fmt, form, big
):
    # A floating-point format stores the column's nulls as NaN: a TNULL is
    # an integer column's only, and the one the writers picked failed the
    # write ("only an integer column has a TNULL").
    if big and writer == "writer" and form == "none":
        pytest.skip("a list past 2**53 with None is typed int64 in a batch too")
    path = str(tmp_path / "t.fits")
    value = 2**53 + 1 if big else 5
    _write(
        writer,
        path,
        _nullable_ints(form, [0, value], [True, False]),
        schema={"a": {"format": fmt}},
    )
    dtype = np.float32 if fmt == "E" else np.float64
    _same(_values(path), [float("nan"), float(dtype(value))])
    assert (_card(path, "TFORM1"), _card(path, "TNULL1")) == (fmt, None)


@pytest.mark.parametrize("fmt", ["C", "M"])
@pytest.mark.parametrize("writer", ["table.write", "writer"])
def test_integer_nulls_under_a_complex_format_are_nan_in_both_parts(
    tmp_path, writer, fmt
):
    path = str(tmp_path / "t.fits")
    _write(
        writer,
        path,
        _nullable_ints("arrow", [0, 5], [True, False]),
        schema={"a": {"format": fmt}},
    )
    with fits.open(path) as hdul:
        got = hdul[1].data["a"]
        assert math.isnan(got[0].real) and math.isnan(got[0].imag)
        assert got[1] == 5
        assert hdul[1].header.get("TNULL1") is None


@pytest.mark.parametrize(
    "writer", ["table.write", "torchfits.write", "writer", "HDUList"]
)
def test_big_endian_masked_columns_are_written(tmp_path, writer):
    # A column read from a FITS file (astropy's are big-endian): table.writer
    # failed with "Byte-swapped arrays not supported" (Arrow).
    path = str(tmp_path / "t.fits")
    data = {
        "f": np.ma.MaskedArray(np.array([1.5, 2.0], ">f8"), mask=[1, 0]),
        "i": np.ma.MaskedArray(np.array([7, 5], ">i4"), mask=[1, 0]),
    }
    _write(writer, path, data)
    _same(_values(path, "f"), [float("nan"), 2.0])
    if writer == "writer":
        assert _values(path, "i") == [None, 5]
    else:
        _same(_values(path, "i"), [float("nan"), 5.0])


def test_the_writer_takes_an_astropy_table_read_from_a_fits_file(tmp_path):
    from astropy.table import Table

    source = str(tmp_path / "src.fits")
    columns = [
        fits.Column(
            name="i", format="J", null=-99, array=np.array([1, -99, 3], np.int32)
        ),
        fits.Column(
            name="f", format="E", array=np.array([1.5, np.nan, 3.5], np.float32)
        ),
    ]
    fits.BinTableHDU.from_columns(columns).writeto(source)
    path = str(tmp_path / "t.fits")
    _write("writer", path, Table.read(source))
    assert _values(path, "i") == [1, None, 3]
    _same(_values(path, "f"), [1.5, float("nan"), 3.5])
