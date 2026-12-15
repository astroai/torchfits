"""An ASCII-table field that matches its ``TNULLn`` reads as a null.

CFITSIO does not convert a field matching its column's ``TNULLn`` string; it
leaves the cell alone unless it is given a value for it, which the reader
did not give, so every read API returned what the cell's memory held. A null
field reads as NaN in a floating-point column, as the column's ``TNULLn`` in
an integer column when that is an integer, else as the dtype's smallest
value; the Arrow paths read each of them as a null.
"""

import math

import numpy as np
import pyarrow as pa
import pytest

import torchfits.table as table


def _card(key, value):
    return f"{key:<8}= {value:>20}".ljust(80).encode()


def _ascii_table(path, tform, fields, tnull=None, extra=()):
    """A one-column (``a``) ASCII table holding *fields* as they are."""
    width = len(fields[0])
    primary = b"".join(
        [_card("SIMPLE", "T"), _card("BITPIX", "8"), _card("NAXIS", "0")]
    )
    cards = [
        _card("XTENSION", "'TABLE   '"),
        _card("BITPIX", "8"),
        _card("NAXIS", "2"),
        _card("NAXIS1", str(width)),
        _card("NAXIS2", str(len(fields))),
        _card("PCOUNT", "0"),
        _card("GCOUNT", "1"),
        _card("TFIELDS", "1"),
        _card("TTYPE1", "'a       '"),
        _card("TBCOL1", "1"),
        _card("TFORM1", f"'{tform}'"),
    ]
    if tnull is not None:
        cards.append(_card("TNULL1", tnull))
    cards.extend(_card(key, value) for key, value in extra)
    header = b"".join(cards) + b"END".ljust(80)
    data = b"".join(field.encode() for field in fields)
    with open(path, "wb") as f:
        f.write((primary + b"END".ljust(80)).ljust(2880, b" "))
        f.write(header.ljust(2880, b" "))
        f.write(data.ljust(2880, b" "))
    return str(path)


NAN = float("nan")

# (TFORM, TNULLn card, fields, valid values, what the null field reads as)
CASES = {
    "integer TNULL filling the field": (
        "I6",
        "-32768",
        ["     1", "-32768", "     3"],
        -32768,
    ),
    "integer TNULL left-justified": ("I6", "-5", ["     1", "-5    ", "     3"], -5),
    "integer TNULL as a string": ("I6", "'-5'", ["     1", "-5    ", "     3"], -5),
    "zero TNULL": ("I6", "'0'", ["     1", "0     ", "     3"], 0),
    "null string, int16 field": ("I4", "'*'", ["   1", "*   ", "   3"], -(2**15)),
    "null string, int32 field": (
        "I6",
        "'NULL'",
        ["     1", "NULL  ", "     3"],
        -(2**31),
    ),
    "null string, int64 field": (
        "I11",
        "'N/A'",
        ["          1", "N/A        ", "          3"],
        -(2**63),
    ),
    "blank TNULL, blank field": ("I6", "''", ["     1", "      ", "     3"], -(2**31)),
    "20-digit integer TNULL": (
        "I20",
        "-9223372036854775808",
        ["                   1", "-9223372036854775808", "                   3"],
        -(2**63),
    ),
    "F field, null string": (
        "F8.2",
        "'NULL'",
        ["    1.00", "NULL    ", "    3.00"],
        NAN,
    ),
    "E field, integer TNULL": (
        "E10.3",
        "'-99'",
        [" 1.000E+00", "-99       ", " 3.000E+00"],
        NAN,
    ),
    "D field, null string": (
        "D12.4",
        "'NaN'",
        ["  1.0000D+00", "NaN         ", "  3.0000D+00"],
        NAN,
    ),
}


def _same(got, want):
    if isinstance(want, float) and math.isnan(want):
        return isinstance(got, float) and math.isnan(got)
    return got == want


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_null_field_reads_as_a_null(tmp_path, case):
    tform, tnull, fields, _ = CASES[case]
    path = _ascii_table(tmp_path / "t.fits", tform, fields, tnull)
    assert table.read(path, hdu=1)["a"].to_pylist() == [1, None, 3]
    assert table.read(path, hdu=1, rows=[1, 2])["a"].to_pylist() == [None, 3]
    scanned = [
        v
        for batch in table.scan(path, hdu=1, batch_size=2)
        for v in batch["a"].to_pylist()
    ]
    assert scanned == [1, None, 3]


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_null_field_reads_as_its_fill_value_in_read_torch(tmp_path, case):
    tform, tnull, fields, fill = CASES[case]
    path = _ascii_table(tmp_path / "t.fits", tform, fields, tnull)
    values = table.read_torch(path, hdu=1)["a"].tolist()
    assert values[0] == 1 and values[2] == 3
    assert _same(values[1], fill)


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_filter_never_matches_a_null_field(tmp_path, case):
    tform, tnull, fields, _ = CASES[case]
    path = _ascii_table(tmp_path / "t.fits", tform, fields, tnull)
    assert table.read(path, hdu=1, where="a > 0")["a"].to_pylist() == [1, 3]
    assert table.read(path, hdu=1, where="a IS NULL")["a"].to_pylist() == [None]
    assert table.read_torch(path, hdu=1, where="a > 0")["a"].tolist() == [1, 3]


def test_a_scaled_null_field_reads_as_nan(tmp_path):
    # TSCAL/TZERO make the column float64; the null field is NaN after it.
    path = _ascii_table(
        tmp_path / "t.fits",
        "I6",
        ["     1", "NULL  ", "     3"],
        "'NULL'",
        extra=[("TSCAL1", "2.0"), ("TZERO1", "10.0")],
    )
    values = table.read_torch(path, hdu=1)["a"].tolist()
    assert values[0] == 12.0 and math.isnan(values[1]) and values[2] == 16.0
    assert table.read(path, hdu=1)["a"].to_pylist() == [12.0, None, 16.0]


def test_a_field_that_is_not_null_reads_as_its_number(tmp_path):
    # Only the field equal to the TNULLn string is null: '-5' left in a
    # field read as -5 by value, ' -50' is a number.
    path = _ascii_table(tmp_path / "t.fits", "I4", ["  -5", " -50", "-5  "], "'-5'")
    assert table.read(path, hdu=1)["a"].to_pylist() == [None, -50, None]
    assert table.read_torch(path, hdu=1)["a"].tolist() == [-5, -50, -5]


def test_the_stream_writers_ascii_nulls_read_back_as_nulls(tmp_path):
    # table.writer stores an ASCII table's nulls as its TNULLn sentinel,
    # a field the width of the column: the reader returned garbage for it.
    path = str(tmp_path / "t.fits")
    with table.writer(path, table_type="ascii") as writer:
        writer.write(pa.table({"a": pa.array([1, None, 3], pa.int16())}))
    assert table.read(path, hdu=1)["a"].to_pylist() == [1, None, 3]
    assert table.read_torch(path, hdu=1)["a"].tolist() == [1, -32768, 3]


def test_an_ascii_column_without_nulls_reads_as_before(tmp_path):
    path = _ascii_table(
        tmp_path / "t.fits", "I6", ["     1", "     2", "     3"], "'NULL'"
    )
    assert table.read(path, hdu=1)["a"].to_pylist() == [1, 2, 3]
    assert np.array_equal(table.read_torch(path, hdu=1)["a"].numpy(), [1, 2, 3])
