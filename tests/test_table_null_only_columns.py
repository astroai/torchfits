"""A column of nulls only takes its column's type on every writer.

A column whose cells are all null and that has no type of its own -- ``None``
or ``pandas.NA`` in a list, tuple, object array or pandas ``object`` column, a
pandas ``string`` column of nulls, an Arrow ``null`` column, a polars ``Null``
one -- is the nulls of the format ``schema=`` (or ``format=``) gives it, of
the column's own type in a stream's later batch, a replacement or a row
mutation, and else blank one-character strings ('1A', 'A1' in an ASCII table).

1.4.0 wrote ``[None, None]`` under ``format='J'`` (or ``E``, ``2E``, ``I6``...)
as zeros, raised "not an ASCII (A) column" or ``std::bad_cast`` for an object
array or an Arrow column of nulls under a binary-table format, refused a
pandas ``string`` one, wrote a list of nulls with no format as
variable-length cells ('1PE') where an object array gave blanks ('1A') and a
polars ``Null`` column float32 NaN ('1E'), failed with "Failed to create
table" for a list of nulls in an ASCII table, refused a later batch of nulls
in ``table.writer`` ("batch holds vla values") and failed with
``std::bad_cast`` in a variable-length one. The series' column writes stored
``insert_column(..., [None, None])`` as float64 NaN (1.4.0: blanks), refused
nulls replacing a character or variable-length column, and the row
mutations failed with a repeat mismatch for ``2E`` and ``8X`` columns.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")

import torchfits  # noqa: E402
import torchfits.table as table  # noqa: E402

K = np.arange(2, dtype=np.int16)

# Columns of two nulls with no type of their own.
UNTYPED = {
    "list": lambda: [None, None],
    "tuple": lambda: (None, pd.NA),
    "object-array": lambda: np.array([None, None], dtype=object),
    "pandas-object": lambda: pd.Series([None, None], dtype=object),
    "pandas-string": lambda: pd.Series([None, None], dtype="string"),
    "arrow-null": lambda: pa.nulls(2),
    "polars-null": lambda: pl.Series("x", [None, None]),
}
# The same, as a table of its own.
FRAMES = {
    "pandas-object": lambda: pd.DataFrame({"x": [None, None], "k": K}),
    "pandas-string": lambda: pd.DataFrame(
        {"x": pd.Series([None, None], dtype="string"), "k": K}
    ),
    "polars-null": lambda: pl.DataFrame({"x": pl.Series([None, None]), "k": K}),
    "polars-string": lambda: pl.DataFrame(
        {"x": pl.Series([None, None], dtype=pl.Utf8), "k": K}
    ),
    "arrow-null": lambda: pa.table({"x": pa.nulls(2), "k": K}),
    "arrow-string": lambda: pa.table({"x": pa.nulls(2, pa.string()), "k": K}),
}


def _write(path, data, **kwargs):
    table.write(path, data, overwrite=True, **kwargs)


def _ascii(path, data, **kwargs):
    table.write(path, data, overwrite=True, table_type="ascii", **kwargs)


def _writer(path, data, **kwargs):
    with table.writer(path, overwrite=True, **kwargs) as stream:
        stream.write(data)


def _tf_write(path, data, **kwargs):
    torchfits.write(path, data, overwrite=True, **kwargs)


def _hdulist(path, data, **kwargs):
    torchfits.HDUList([torchfits.TableHDU(data)]).write(path, overwrite=True)


def _compressed(path, data, **kwargs):
    table.write(path, data, overwrite=True, compress=True, **kwargs)


WRITERS = {
    "write": _write,
    "ascii": _ascii,
    "writer": _writer,
    "torchfits.write": _tf_write,
    "HDUList": _hdulist,
    "compressed": _compressed,
}


def _card(path, key, name="x"):
    header = torchfits.read_header(path, hdu=1)
    index = next(i for i in range(1, 99) if header.get(f"TTYPE{i}") == name)
    return header.get(f"{key}{index}")


def _values(path, name="x"):
    return table.read(path, columns=[name])[name].to_pylist()


def _cells(path, name="x"):
    return [cell.tolist() for cell in table.read_torch(path)[name]]


def _complex(path, name="x"):
    # Each cell's (real, imaginary) parts, through the tensor reader.
    cells = table.read_torch(path)[name].reshape(-1).tolist()
    return [[cell.real, cell.imag] for cell in cells]


def _data_unit(path, nbytes):
    with open(path, "rb") as handle:
        raw = handle.read()
    end = raw.index(b"END" + b" " * 77, 2880)
    start = (end // 2880 + 1) * 2880
    return raw[start : start + nbytes]


@pytest.mark.parametrize("form", UNTYPED)
@pytest.mark.parametrize("how", WRITERS)
def test_nulls_only_with_no_format_are_blank_strings(tmp_path, how, form):
    path = str(tmp_path / "t.fits")
    WRITERS[how](path, {"x": UNTYPED[form](), "k": K})
    tform = _card(path, "TFORM")
    assert tform == ("A1" if how == "ascii" else "1A") or (
        how == "compressed" and tform.startswith("1QB")
    )
    assert _values(path) == ["", ""]


@pytest.mark.parametrize("form", FRAMES)
@pytest.mark.parametrize("how", WRITERS)
def test_a_table_column_of_nulls_only_is_blank_strings(tmp_path, how, form):
    path = str(tmp_path / "t.fits")
    WRITERS[how](path, FRAMES[form]())
    assert _values(path) == ["", ""]


@pytest.mark.parametrize(
    "form",
    [
        lambda: pd.Series([], dtype="string"),
        lambda: pl.Series("x", [], dtype=pl.Utf8),
        lambda: pa.array([], pa.string()),
    ],
    ids=["pandas-string", "polars-string", "arrow-string"],
)
@pytest.mark.parametrize("how", WRITERS)
def test_a_string_column_of_no_rows_is_a_string_column(tmp_path, how, form):
    # A pandas or polars one had no cell to type it: refused.
    path = str(tmp_path / "t.fits")
    WRITERS[how](path, {"x": form(), "k": K[:0]})
    tform = _card(path, "TFORM")
    assert tform in ("1A", "A1") or tform.startswith("1QB")


@pytest.mark.parametrize(
    "form",
    [
        lambda: np.array([], dtype=object),
        lambda: pa.nulls(0),
        lambda: pl.Series("x", [], dtype=pl.Null),
    ],
    ids=["object-array", "arrow-null", "polars-null"],
)
@pytest.mark.parametrize("how", ["write", "writer", "torchfits.write"])
def test_nulls_of_no_rows_and_no_type_are_refused(tmp_path, how, form):
    # A polars one was float32 ('1E') on table.write, refused by table.writer.
    path = tmp_path / "t.fits"
    with pytest.raises(ValueError, match="'x'.*cannot infer a FITS format"):
        WRITERS[how](str(path), {"x": form(), "k": K[:0]})
    assert not path.exists()


FORMATS = [
    # format, (TFORM, TNULL) written, values read back
    ("J", ("J", -(2**31)), [None, None]),
    ("K", ("K", -(2**63)), [None, None]),
    ("B", ("B", 255), [None, None]),
    ("E", ("E", None), [math.nan, math.nan]),
    ("D", ("D", None), [math.nan, math.nan]),
    ("2E", ("2E", None), [[math.nan] * 2] * 2),
    ("10A", ("10A", None), ["", ""]),
    ("PE", ("PE", None), [[], []]),
    ("QD", ("QD", None), [[], []]),
    ("L", ("L", None), [False, False]),
]


def _same(got, expected):
    if isinstance(expected, list):
        assert isinstance(got, list) and len(got) == len(expected)
        for g, e in zip(got, expected):
            _same(g, e)
    elif isinstance(expected, float) and math.isnan(expected):
        assert isinstance(got, float) and math.isnan(got)
    else:
        assert got == expected


@pytest.mark.parametrize("form", ["list", "object-array", "arrow-null", "polars-null"])
@pytest.mark.parametrize("fmt, cards, expected", FORMATS, ids=[f[0] for f in FORMATS])
@pytest.mark.parametrize("how", ["write", "writer"])
def test_nulls_only_take_the_schema_format(tmp_path, how, fmt, cards, expected, form):
    # 1.4.0 wrote the list as zeros under the integer and floating-point
    # formats and 2E, and raised for most other forms ("not an ASCII (A)
    # column", std::bad_cast).
    path = str(tmp_path / "t.fits")
    WRITERS[how](path, {"x": UNTYPED[form](), "k": K}, schema={"x": {"format": fmt}})
    assert (_card(path, "TFORM"), _card(path, "TNULL")) == cards
    if fmt in ("PE", "QD"):
        assert _cells(path) == expected
    else:
        _same(_values(path), expected)
    if fmt == "L":
        assert _data_unit(path, 6) == b"\0\0\0\0\0\1"  # logical nulls, k 0 and 1


@pytest.mark.parametrize("form", ["list", "object-array", "arrow-null", "polars-null"])
@pytest.mark.parametrize("fmt", ["C", "M", "2C"])
@pytest.mark.parametrize("how", ["write", "writer"])
def test_nulls_only_in_a_complex_column_are_nan_in_both_parts(tmp_path, how, fmt, form):
    # 1.4.0 wrote the list as zeros; np.nan would give nan+0j, whose
    # imaginary part reads back as a value. The row mutations write
    # nan+nanj.
    path = str(tmp_path / "t.fits")
    WRITERS[how](path, {"x": UNTYPED[form](), "k": K}, schema={"x": {"format": fmt}})
    assert _card(path, "TFORM") == fmt
    _same(_complex(path), [[math.nan, math.nan]] * (4 if fmt == "2C" else 2))


@pytest.mark.parametrize("how", ["write", "writer"])
def test_nulls_only_take_the_schema_null(tmp_path, how):
    path = str(tmp_path / "t.fits")
    WRITERS[how](
        path, {"x": [None, None], "k": K}, schema={"x": {"format": "J", "null": -9}}
    )
    assert _card(path, "TNULL") == -9
    assert _values(path) == [None, None]


@pytest.mark.parametrize("how", ["write", "writer"])
def test_nulls_only_in_a_bit_column_are_refused(tmp_path, how):
    path = tmp_path / "t.fits"
    with pytest.raises(ValueError, match="'x' of FITS format '8X' has no null"):
        WRITERS[how](
            str(path), {"x": [None, None], "k": K}, schema={"x": {"format": "8X"}}
        )
    assert not path.exists()


@pytest.mark.parametrize(
    "fmt, tnull, expected",
    [
        ("I6", None, [None, None]),
        ("A10", None, ["", ""]),
        ("E12.4", "NULL", [None, None]),
    ],
)
@pytest.mark.parametrize("how", ["ascii", "ascii-writer"])
def test_nulls_only_take_an_ascii_format(tmp_path, how, fmt, tnull, expected):
    path = str(tmp_path / "t.fits")
    schema = {"x": {"format": fmt} | ({} if tnull is None else {"null": tnull})}
    if how == "ascii":
        _ascii(path, {"x": [None, None], "k": K}, schema=schema)
    else:
        _writer(path, {"x": [None, None], "k": K}, schema=schema, table_type="ascii")
    assert _card(path, "TFORM") == fmt
    assert _values(path) == expected


def test_ascii_float_nulls_only_are_null_text_as_any_float_nulls(tmp_path):
    # As a float column with some nulls: an ASCII field has no NaN, and the
    # column's TNULLn is 'NULL'.
    path = str(tmp_path / "t.fits")
    _ascii(path, {"x": [None, None], "k": K}, schema={"x": {"format": "E12.4"}})
    assert table.read(path).column("x").to_pylist() == [None, None]
    assert torchfits.read_header(path, 1)["TNULL1"] == "NULL"


# A stream's later batch of nulls only: the column's type.
LAID_OUT = [
    ("str", ["ab", "cd"], {}, ["", ""]),
    ("float", np.array([1.5, 2.5]), {}, [math.nan, math.nan]),
    ("int", np.array([1, 2], np.int16), {"x": {"null": -5}}, [None, None]),
    ("bool", np.array([True, False]), {}, [False, False]),
    (
        "vector",
        np.array([[1.0, 2.0], [3.0, 4.0]], np.float32),
        {},
        [[math.nan] * 2] * 2,
    ),
]
LATER = dict(
    UNTYPED,
    **{
        "arrow-typed": lambda: pa.nulls(2, pa.int64()),
        "pandas-float": lambda: pd.Series([None, None], dtype="Float32"),
    },
)


@pytest.mark.parametrize("form", LATER)
@pytest.mark.parametrize(
    "kind, first, schema, expected", LAID_OUT, ids=[k[0] for k in LAID_OUT]
)
def test_a_later_batch_of_nulls_takes_the_column_type(
    tmp_path, kind, first, schema, expected, form
):
    # 1.4.0: "batch holds vla values, but the column was laid out for str
    # (num) values".
    path = str(tmp_path / "s.fits")
    with table.writer(path, schema=schema or None) as stream:
        stream.write({"x": first})
        stream.write({"x": LATER[form]()})
    _same(_values(path)[2:], expected)


@pytest.mark.parametrize("form", LATER)
def test_a_later_batch_of_nulls_in_a_complex_column(tmp_path, form):
    path = str(tmp_path / "s.fits")
    with table.writer(path) as stream:
        stream.write({"x": np.array([1 + 2j, 3 + 4j], np.complex64)})
        stream.write({"x": LATER[form]()})
    _same(_complex(path), [[1.0, 2.0], [3.0, 4.0]] + [[math.nan, math.nan]] * 2)


@pytest.mark.parametrize("form", LATER)
def test_a_later_batch_of_nulls_takes_variable_length_cells(tmp_path, form):
    # 1.4.0: std::bad_cast for all but a list.
    path = str(tmp_path / "s.fits")
    with table.writer(path) as stream:
        stream.write({"x": [np.array([1.0, 2.0]), np.array([3.0])]})
        stream.write({"x": LATER[form]()})
    assert _cells(path) == [[1.0, 2.0], [3.0], [], []]


def test_a_later_arrow_batch_of_nulls_takes_the_column_type(tmp_path):
    path = str(tmp_path / "s.fits")
    with table.writer(path) as stream:
        stream.write(pa.table({"x": pa.array(["ab", "cd"]), "y": pa.array([1.5, 2.5])}))
        stream.write(pa.table({"x": pa.nulls(1), "y": pa.nulls(1, pa.int64())}))
    assert _values(path) == ["ab", "cd", ""]
    _same(_values(path, "y"), [1.5, 2.5, math.nan])


def test_a_later_batch_of_nulls_needs_the_integer_column_null(tmp_path):
    # As a batch with some nulls does: the header holds no TNULL.
    path = tmp_path / "s.fits"
    for later in ([None, None], [None, 3]):
        with pytest.raises(ValueError, match="'x' has null values but no TNULL"):
            with table.writer(str(path), overwrite=True) as stream:
                stream.write({"x": np.array([1, 2], np.int32)})
                stream.write({"x": later})
        assert not path.exists()


def test_a_first_batch_of_nulls_lays_out_blank_strings(tmp_path):
    # Later batches are of that type; schema= gives another.
    path = tmp_path / "s.fits"
    with table.writer(str(path)) as stream:
        stream.write({"x": [None, None]})
        stream.write({"x": ["a"]})
    assert _values(str(path)) == ["", "", "a"]
    with pytest.raises(
        TypeError, match="'x' holds numbers, which its FITS format '1A'"
    ):
        with table.writer(str(path), overwrite=True) as stream:
            stream.write({"x": [None, None]})
            stream.write({"x": np.array([1.5])})


@pytest.mark.parametrize("form", UNTYPED)
def test_insert_column_of_nulls_only_is_blank_strings(tmp_path, form):
    # The series stored a list as float64 NaN (1.4.0: blanks), and refused
    # Arrow nulls.
    path = str(tmp_path / "t.fits")
    table.write(path, {"k": K})
    table.insert_column(path, "x", UNTYPED[form]())
    assert _card(path, "TFORM") == "1A"
    assert _values(path) == ["", ""]


@pytest.mark.parametrize(
    "fmt, expected",
    [
        ("E", [math.nan, math.nan]),
        ("2E", [[math.nan] * 2] * 2),
        ("10A", ["", ""]),
        ("PE", [[], []]),
        ("L", [False, False]),
        ("C", [[math.nan, math.nan]] * 2),
    ],
)
@pytest.mark.parametrize("form", ["list", "arrow-null"])
def test_insert_column_of_nulls_only_takes_its_format(tmp_path, form, fmt, expected):
    # 10A, PE and 2E refused them (string dtype, VLA values, 1 element), and
    # C stored a list as nan+0j.
    path = str(tmp_path / "t.fits")
    table.write(path, {"k": K})
    table.insert_column(path, "x", UNTYPED[form](), format=fmt)
    assert _card(path, "TFORM") == fmt
    if fmt == "PE":
        assert _cells(path) == expected
    elif fmt == "C":
        _same(_complex(path), expected)
    else:
        _same(_values(path), expected)


BASE = {
    "A": ["ab", "cd"],
    "E": np.array([1.5, 2.5], np.float32),
    "Jn": np.array([1, 2], np.int32),
    "L": np.array([True, False]),
    "PE": [np.array([1.0], np.float32), np.array([2.0, 3.0], np.float32)],
    "V": np.array([[1, 2], [3, 4]], np.float32),
    "C": np.array([1 + 2j, 3 + 4j], np.complex64),
    "X": np.array([[1, 0, 1, 0, 1, 0, 1, 0]] * 2, bool),
}
BASE_SCHEMA = {"Jn": {"format": "J", "null": -9}, "X": {"format": "8X"}}
NULLS = {
    "A": ["", ""],
    "E": [math.nan, math.nan],
    "Jn": [None, None],
    "L": [False, False],
    "PE": [[], []],
    "V": [[math.nan] * 2] * 2,
    "C": [[math.nan, math.nan]] * 2,
}


def _base(path):
    table.write(path, BASE, schema=BASE_SCHEMA, overwrite=True)


def _got(path, name):
    if name == "C":
        return _complex(path, name)
    return _cells(path, name) if name == "PE" else _values(path, name)


@pytest.mark.parametrize("form", ["list", "arrow-null"])
@pytest.mark.parametrize("name", NULLS)
def test_replace_column_with_nulls_only_takes_the_column_type(tmp_path, name, form):
    # A, PE and V refused them (string dtype, VLA values, 1 element per row).
    path = str(tmp_path / "t.fits")
    _base(path)
    table.replace_column(path, name, UNTYPED[form]())
    _same(_got(path, name), NULLS[name])


@pytest.mark.parametrize("op", ["update_rows", "append_rows", "insert_rows"])
@pytest.mark.parametrize("name", NULLS)
def test_row_mutations_of_nulls_only_take_the_column_type(tmp_path, name, op):
    # V failed with "repeat mismatch for 2E: column repeat=2 payload width=1".
    path = str(tmp_path / "t.fits")
    _base(path)
    if op == "update_rows":
        table.update_rows(path, {name: [None]}, row_slice=(0, 1))
        row = 0
    else:
        rows = {k: (pa.nulls(1) if k == name else v[:1]) for k, v in BASE.items()}
        if op == "append_rows":
            table.append_rows(path, rows)
            row = 2
        else:
            table.insert_rows(path, rows, row=0)
            row = 0
    _same(_got(path, name)[row], NULLS[name][0])


@pytest.mark.parametrize("op", ["replace_column", "update_rows", "append_rows"])
def test_nulls_only_in_a_bit_column_write_are_refused(tmp_path, op):
    # The row mutations failed with an opaque repeat mismatch.
    path = str(tmp_path / "t.fits")
    _base(path)
    with pytest.raises(ValueError, match="'X' of FITS format '8X' has no null"):
        if op == "replace_column":
            table.replace_column(path, "X", [None, None])
        elif op == "update_rows":
            table.update_rows(path, {"X": [None]}, row_slice=(0, 1))
        else:
            table.append_rows(
                path, {k: ([None] if k == "X" else v[:1]) for k, v in BASE.items()}
            )
    assert _cells(path, "X") == BASE["X"].tolist()
