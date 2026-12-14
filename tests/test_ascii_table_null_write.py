"""Every writer of ASCII-table rows writes a null cell as its TNULLn text.

An ASCII table (``XTENSION = 'TABLE'``) stores values as text, so its null
is a field holding the column's ``TNULLn`` (FITS 4.0 sec. 7.2.2). The rule:

- A cell is null when the input marks it (an Arrow null, a masked element,
  a NaN) or holds what the readers return for a null field of the column:
  the ``TNULLn`` integer, or the dtype's minimum under a ``TNULLn`` that is
  no integer of the dtype (``read_torch``'s null).
- It is written as the ``TNULLn`` text, left-justified and blank-padded: the
  field torchfits, CFITSIO (which compares the field's start) and astropy
  read as null. ``table.write``, ``table.writer``, ``append_rows``,
  ``insert_rows``, ``update_rows`` and the column rewrites all do.
- The ``TNULLn`` is the schema's ``null`` (any text), else the header's
  card, else, in an existing table, its card. A header's integer card that
  a valid value of a column marking its nulls holds is the null of the
  column the header was read with, not of this one. An integer column with
  nulls and no ``TNULLn`` gets one picked; a float column with nulls and
  none, a ``TNULLn`` wider than the field and an infinity are refused
  before anything is written.

Before, a rewrite (``insert_column``, ``replace_column``) of a table with
null fields failed ('datatype conversion overflow', 'cannot store NaN'),
``read_torch`` -> ``table.write`` turned a null into the valid value
-2147483648, and ``append_rows`` / ``update_rows`` given a NaN wrote the
text 'nan', after which the table no longer read.
"""

from __future__ import annotations

import math
import shutil

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
import torchfits.table as table
from torchfits._table import mutation


def _card(key, value):
    return f"{key:<8}= {value:>20}".ljust(80).encode()


def _ascii_table(path, columns, rows):
    """An ASCII table of *columns* ``(name, tform, width, tnull, extra)``
    holding the fields *rows* as they are."""
    primary = b"".join(
        [_card("SIMPLE", "T"), _card("BITPIX", "8"), _card("NAXIS", "0")]
    )
    width = sum(c[2] for c in columns)
    cards = [
        _card("XTENSION", "'TABLE   '"),
        _card("BITPIX", "8"),
        _card("NAXIS", "2"),
        _card("NAXIS1", str(width)),
        _card("NAXIS2", str(len(rows))),
        _card("PCOUNT", "0"),
        _card("GCOUNT", "1"),
        _card("TFIELDS", str(len(columns))),
    ]
    start = 1
    for n, (name, tform, w, tnull, extra) in enumerate(columns, 1):
        cards += [
            _card(f"TTYPE{n}", f"'{name}'"),
            _card(f"TBCOL{n}", str(start)),
            _card(f"TFORM{n}", f"'{tform}'"),
        ]
        if tnull is not None:
            cards.append(_card(f"TNULL{n}", tnull))
        cards += [_card(f"{key}{n}", value) for key, value in extra]
        start += w
    for row in rows:
        assert [len(f) for f in row] == [c[2] for c in columns]
    header = b"".join(cards) + b"END".ljust(80)
    data = b"".join(f.encode() for row in rows for f in row)
    with open(path, "wb") as f:
        f.write((primary + b"END".ljust(80)).ljust(2880, b" "))
        f.write(header.ljust(2880, b" "))
        f.write(data.ljust(2880, b" "))
    return str(path)


def _rows(path):
    """HDU 1's stored rows, as text."""
    raw = open(path, "rb").read()
    hdr = torchfits.read_header(str(path), hdu=1)
    ends = [i for i in range(0, len(raw), 2880) if b"END     " in _ends(raw, i)]
    start = ends[1] + 2880
    width, nrows = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
    return [
        raw[start + r * width : start + (r + 1) * width].decode() for r in range(nrows)
    ]


def _ends(raw, block):
    cards = raw[block : block + 2880]
    return b"".join(
        cards[i : i + 8] for i in range(0, len(cards), 80) if cards[i : i + 3] == b"END"
    )


def _values(path, name="a"):
    return table.read(str(path), hdu=1).column(name).to_pylist()


# (column, null field, valid fields, values read): a column's TNULLn kinds.
KINDS = {
    "I6-text": (
        ("a", "I6", 6, "'NULL'", ()),
        "NULL  ",
        ("     1", "     3"),
        [1, None, 3],
    ),
    "I4-star": (("a", "I4", 4, "'*'", ()), "*   ", ("   1", "   3"), [1, None, 3]),
    "I6-value": (
        ("a", "I6", 6, "-99", ()),
        "-99   ",
        ("     1", "     3"),
        [1, None, 3],
    ),
    "F8.2-text": (
        ("a", "F8.2", 8, "'NULL'", ()),
        "NULL    ",
        ("    1.50", "    2.50"),
        [1.5, None, 2.5],
    ),
    "I6-scaled": (
        ("a", "I6", 6, "'NULL'", (("TSCAL", "2.0"),)),
        "NULL  ",
        ("     1", "     3"),
        [2.0, None, 6.0],
    ),
}


def _source(tmp_path, kind):
    column, null, (one, three), _ = KINDS[kind]
    return _ascii_table(tmp_path / "src.fits", [column], [[one], [null], [three]])


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("op", ["insert_column", "replace_column"])
def test_column_rewrites_keep_null_fields(tmp_path, kind, op):
    path = _source(tmp_path, kind)
    column, null, _, want = KINDS[kind]
    mutation.insert_column(path, "z", np.array([1, 2, 3], np.int32))
    if op == "replace_column":
        mutation.replace_column(path, "z", np.array([4, 5, 6], np.int32))
    assert _values(path) == want
    hdr = torchfits.read_header(path, hdu=1)
    assert str(hdr["TNULL1"]) == column[3].strip("'")
    assert hdr["TFORM1"] == column[1]
    assert _rows(path)[1][: column[2]] == null


def _three_columns(tmp_path):
    return _ascii_table(
        tmp_path / "src.fits",
        [
            ("a", "I6", 6, "'NULL'", ()),
            ("n", "I6", 6, "-99", ()),
            ("f", "F8.2", 8, "'NULL'", ()),
        ],
        [
            ["     1", "     1", "    1.50"],
            ["NULL  ", "-99   ", "NULL    "],
            ["     3", "     3", "    2.50"],
        ],
    )


@pytest.mark.parametrize("reader", ["read_torch", "read"])
@pytest.mark.parametrize("writer", ["write", "writer"])
def test_read_then_write_under_the_source_header_keeps_nulls(tmp_path, reader, writer):
    src = _three_columns(tmp_path)
    hdr = torchfits.read_header(src, hdu=1)
    data = getattr(table, reader)(src, hdu=1)
    out = str(tmp_path / "out.fits")
    if writer == "write":
        table.write(out, data, header=hdr, table_type="ascii")
    else:
        with table.writer(out, header=hdr, table_type="ascii") as w:
            w.write(data)
    assert table.read(out, hdu=1).to_pydict() == {
        "a": [1, None, 3],
        "n": [1, None, 3],
        "f": [1.5, None, 2.5],
    }
    out_hdr = torchfits.read_header(out, hdu=1)
    assert [out_hdr[f"TNULL{i}"] for i in (1, 2, 3)] == ["NULL", -99, "NULL"]
    # Integer columns keep an integer field.
    assert out_hdr["TFORM1"].startswith("I") and out_hdr["TFORM2"].startswith("I")
    assert _rows(out)[1].split() == ["NULL", "-99", "NULL"]


@pytest.mark.parametrize("kind", ["I6-text", "I6-value", "F8.2-text"])
def test_row_writes_write_nan_as_the_null_field(tmp_path, kind):
    column, null, (one, three), _ = KINDS[kind]
    base = _ascii_table(tmp_path / "base.fits", [column], [[one], [one], [three]])
    float_column = column[1].startswith("F")

    path = str(tmp_path / "append.fits")
    shutil.copy(base, path)
    mutation.append_rows(path, {"a": np.array([math.nan, 5.0])})
    assert _values(path)[3:] == [None, 5.0 if float_column else 5]
    assert _rows(path)[3] == null

    path = str(tmp_path / "update.fits")
    shutil.copy(base, path)
    mutation.update_rows(path, {"a": np.array([math.nan])}, (1, 2))
    assert _values(path)[1] is None
    assert _rows(path)[1] == null

    path = str(tmp_path / "insert.fits")
    shutil.copy(base, path)
    mutation.insert_rows(path, {"a": np.array([math.nan])}, row=0)
    assert _values(path)[0] is None
    assert _rows(path)[0] == null


def test_append_without_the_column_writes_null_fields(tmp_path):
    path = _ascii_table(
        tmp_path / "t.fits",
        [("a", "I6", 6, "'NULL'", ()), ("b", "F8.2", 8, None, ())],
        [["     1", "    1.00"]],
    )
    mutation.append_rows(path, {"b": np.array([2.0, 3.0])})
    assert table.read(path, hdu=1).to_pydict() == {
        "a": [1, None, None],
        "b": [1.0, 2.0, 3.0],
    }
    assert [row[:6] for row in _rows(path)] == ["     1", "NULL  ", "NULL  "]


def test_a_value_tnull_null_field_starts_the_field(tmp_path):
    # CFITSIO compares a field's start with TNULLn: '   -99' is the value -99
    # to it, '-99   ' a null.
    out = str(tmp_path / "out.fits")
    table.write(
        out,
        {"a": np.ma.MaskedArray(np.array([1, 0, 3], np.int32), mask=[0, 1, 0])},
        table_type="ascii",
        schema={"a": {"null": -99}},
    )
    assert _values(out) == [1, None, 3]
    assert _rows(out)[1].startswith("-99 ")


@pytest.mark.parametrize(
    "data",
    [
        pa.table({"a": pa.array([1, None, 3], pa.int32())}),
        {"a": np.ma.MaskedArray(np.array([1, 7, 3], np.int32), mask=[0, 1, 0])},
        {"a": torch.tensor([1.5, math.nan, 3.5])},
        pa.table({"a": pa.array([1.5, None, 3.5])}),
    ],
    ids=["arrow-int", "masked-int", "tensor-nan", "arrow-float"],
)
@pytest.mark.parametrize("stream", [False, True])
def test_new_nulls_take_the_schema_text_tnull(tmp_path, data, stream):
    out = str(tmp_path / "out.fits")
    schema = {"a": {"null": "N/A"}}
    if stream:
        with table.writer(out, table_type="ascii", schema=schema) as w:
            w.write(data)
    else:
        table.write(out, data, table_type="ascii", schema=schema)
    values = _values(out)
    assert values[1] is None and values[0] in (1, 1.5)
    hdr = torchfits.read_header(out, hdu=1)
    assert hdr["TNULL1"] == "N/A"
    integer = values[0] == 1
    assert hdr["TFORM1"].startswith("I") == integer
    assert _rows(out)[1].rstrip() == "N/A"


def test_insert_column_takes_a_text_tnull(tmp_path):
    path = _source(tmp_path, "I6-text")
    mutation.insert_column(path, "z", np.array([1.0, math.nan, 3.0]), tnull="NA")
    assert _values(path, "z") == [1.0, None, 3.0]
    assert torchfits.read_header(path, hdu=1)["TNULL2"] == "NA"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "values, tnull",
    [
        # A valid -1 holds the header's TNULL1 = -1: the column picks its own.
        ([1, None, -1, 5], -32768),
        # No valid value holds it: the header's card stays the column's null.
        ([1, None, 2, 5], -1),
    ],
)
def test_a_headers_integer_tnull_is_kept_unless_a_valid_value_holds_it(
    tmp_path, stream, values, tnull
):
    src = str(tmp_path / "src.fits")
    table.write(src, {"a": np.array([1, -1, 3], np.int16)}, schema={"a": {"null": -1}})
    header = torchfits.read_header(src, hdu=1)
    out = str(tmp_path / "out.fits")
    data = pa.table({"a": pa.array(values, pa.int16())})
    if stream:
        with table.writer(out, header=header, table_type="ascii") as w:
            w.write(data)
    else:
        table.write(out, data, header=header, table_type="ascii")
    assert _values(out) == values
    assert torchfits.read_header(out, hdu=1)["TNULL1"] == tnull


def test_integer_nulls_without_a_tnull_get_one(tmp_path):
    out = str(tmp_path / "out.fits")
    table.write(
        out, pa.table({"a": pa.array([1, None, 3], pa.int32())}), table_type="ascii"
    )
    assert _values(out) == [1, None, 3]
    hdr = torchfits.read_header(out, hdu=1)
    assert hdr["TNULL1"] == -(2**31) and hdr["TFORM1"] == "I11"


@pytest.mark.parametrize("stream", [False, True])
def test_float_nulls_without_a_tnull_are_null_text(tmp_path, stream):
    # 'NULL', which no number's text begins with ('*' in a narrower field),
    # as an integer column gets a TNULLn picked: they were refused.
    out = str(tmp_path / "out.fits")
    data = {"a": np.array([1.0, math.nan]), "n": np.array([2.5, math.nan])}
    schema = {"n": {"format": "F3.1"}}
    if stream:
        with table.writer(out, table_type="ascii", schema=schema) as w:
            w.write(data)
            w.write({"a": np.array([math.nan]), "n": np.array([1.5])})
    else:
        table.write(out, data, table_type="ascii", schema=schema)
    cards = torchfits.read_header(out, 1)
    assert (cards["TNULL1"], cards["TNULL2"]) == ("NULL", "*")
    got = table.read(out)
    expected = [1.0, None, None] if stream else [1.0, None]
    assert got.column("a").to_pylist() == expected
    assert got.column("n").to_pylist()[:2] == [2.5, None]


def test_float_nulls_in_a_later_batch_need_the_first_batchs_tnull(tmp_path):
    # Its header is written: a null text picked now would read as no number.
    out = tmp_path / "out.fits"
    with pytest.raises(ValueError, match="'a' has null values"):
        with table.writer(str(out), table_type="ascii") as w:
            w.write({"a": np.array([1.0, 2.0])})
            w.write({"a": np.array([math.nan])})
    assert not out.exists()


def test_float_nulls_in_a_row_mutation_need_a_tnull(tmp_path):
    out = str(tmp_path / "out.fits")
    table.write(out, {"a": np.array([1.0, 2.0])}, table_type="ascii")
    before = open(out, "rb").read()
    with pytest.raises(ValueError, match="'a' has null values"):
        table.append_rows(out, {"a": np.array([math.nan])})
    assert open(out, "rb").read() == before


@pytest.mark.parametrize("how", ["read", "read_torch"])
def test_a_scaled_integer_field_with_nulls_is_written_back_under_its_header(
    tmp_path, how
):
    # Read as floats, its nulls had no TNULLn: the header's integer '-99'
    # is no null of a float field, whose text CFITSIO matches by prefix.
    fits = pytest.importorskip("astropy.io.fits")
    src = str(tmp_path / "src.fits")
    column = fits.Column(name="s", format="I5", null="-99", array=np.array([1, -99, 3]))
    fits.TableHDU.from_columns([column]).writeto(src)
    with fits.open(src, mode="update") as hdul:
        hdul[1].header["TSCAL1"] = 2.0
        hdul[1].header["TZERO1"] = 1.0
    data = table.read(src) if how == "read" else table.read_torch(src)
    out = str(tmp_path / "out.fits")
    table.write(out, data, header=torchfits.read_header(src, 1), table_type="ascii")
    assert table.read(out).column("s").to_pylist() == [3.0, None, 7.0]
    assert torchfits.read_header(out, 1)["TNULL1"] == "NULL"


def test_a_tnull_wider_than_the_field_is_refused(tmp_path):
    out = tmp_path / "out.fits"
    with pytest.raises(ValueError, match="does not fit"):
        table.write(
            str(out),
            {"a": np.ma.MaskedArray(np.array([1, 2], np.int16), mask=[0, 1])},
            table_type="ascii",
            schema={"a": {"null": "UNDEFINED", "format": "I4"}},
        )
    assert not out.exists()


@pytest.mark.parametrize(
    "op, rows, match",
    [
        ("append", {"a": np.array([math.nan])}, "TNULLn"),
        ("append", {"a": np.array([math.inf])}, "infinite"),
        ("update", {"a": np.array([-math.inf])}, "infinite"),
        ("update", {"a": np.array([math.nan])}, "TNULLn"),
    ],
)
def test_row_writes_refuse_before_writing(tmp_path, op, rows, match):
    path = _ascii_table(
        tmp_path / "t.fits", [("a", "F8.2", 8, None, ())], [["    1.00"]]
    )
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match=match):
        if op == "append":
            mutation.append_rows(path, rows)
        else:
            mutation.update_rows(path, rows, (0, 1))
    assert open(path, "rb").read() == before


def test_row_writes_refuse_a_tnull_wider_than_the_field(tmp_path):
    path = _ascii_table(
        tmp_path / "t.fits", [("a", "I4", 4, "'UNDEFINED'", ())], [["   1"]]
    )
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match="does not fit"):
        mutation.append_rows(path, {"a": np.array([math.nan])})
    assert open(path, "rb").read() == before


def test_astropy_reads_the_null_fields(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    out = str(tmp_path / "out.fits")
    table.write(
        out,
        pa.table(
            {"i": pa.array([1, None, 3], pa.int32()), "f": pa.array([1.5, None, 2.5])}
        ),
        table_type="ascii",
        schema={"i": {"null": "NULL"}, "f": {"null": "NULL"}},
    )
    with fits.open(out) as hdul:
        f = hdul[1].data["f"]
        assert f[0] == 1.5 and math.isnan(f[1]) and f[2] == 2.5
        # astropy fills an integer null field with 0 (it parses, unlike 'nan').
        assert list(hdul[1].data["i"]) == [1, 0, 3]


@pytest.mark.parametrize("fmt", [None, "F8.2"])
@pytest.mark.parametrize("tnull", [-99, "-99"])
@pytest.mark.parametrize("stream", [False, True])
def test_float_nulls_take_an_integer_tnull_text(tmp_path, stream, tnull, fmt):
    # An ASCII TNULLn is text, valid on any field: an integer one on a float
    # column with masked elements failed with "Invalid integer data type 'f'"
    # (np.iinfo).
    out = str(tmp_path / "out.fits")
    schema = {"a": {"tnull": tnull, **({"format": fmt} if fmt else {})}}
    data = {"a": np.ma.MaskedArray([1.5, 2.0, 3.0], mask=[0, 1, 0])}
    if stream:
        with table.writer(out, table_type="ascii", schema=schema) as w:
            w.write(data)
    else:
        table.write(out, data, table_type="ascii", schema=schema)
    assert str(torchfits.read_header(out, 1)["TNULL1"]) == "-99"
    assert _values(out) == [1.5, None, 3.0]
