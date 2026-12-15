"""A header's column cards go to the written columns of their names.

A header that names its columns (``TTYPEn``, as one read from a file does)
annotates those columns: ``TUNITn``, ``TNULLn``, ``TZEROn`` and the other
column cards of a header column go to the written column of its name, on
every table writer, and those of a named column not written go. A column
the header does not name (``TUNIT3`` set by index) annotates the written
column in its place, as does every column of a header without names (a
hand-built ``{"TUNIT1": "m"}``).
"""

import numpy as np
import pytest

import torchfits
import torchfits.table as table
from torchfits import Header
from torchfits.hdu import HDUList, TableHDU, TensorHDU

U16 = np.array([0, 1, 32768, 65535], np.uint16)
A = np.array([1, 7, 3], np.int16)
B = np.array([7, 8, 9], np.int16)
C = np.array([9, 5, 6], np.int16)


def _inserted(out, columns, header):
    torchfits.write(out, np.zeros((2, 2), np.float32))
    torchfits.insert_hdu(out, TableHDU(columns, header=header), index=1)


def _replaced(out, columns, header):
    table.write(out, {"x": np.arange(3, dtype=np.int32)})
    torchfits.replace_hdu(out, 1, TableHDU(columns, header=header))


def _streamed(out, columns, header):
    with table.writer(out, header=header) as writer:
        writer.write(columns)


_PATHS = {
    "to_fits": lambda o, c, h: TableHDU(c, header=h).to_fits(o),
    "hdulist": lambda o, c, h: HDUList(
        [TensorHDU(header=Header()), TableHDU(c, header=h)]
    ).write(o),
    "insert-hdu": _inserted,
    "replace-hdu": _replaced,
    "table.write": lambda o, c, h: table.write(o, c, header=h),
    "table.write-compress": lambda o, c, h: table.write(o, c, header=h, compress=True),
    "write": lambda o, c, h: torchfits.write(o, c, header=h),
    "write-compress": lambda o, c, h: torchfits.write(o, c, header=h, compress=True),
    "table.writer": _streamed,
}


def _source_header(tmp_path):
    src = str(tmp_path / "src.fits")
    table.write(
        src,
        {"a": A, "b": B},
        schema={"a": {"null": 7, "unit": "m"}, "b": {"unit": "s"}},
    )
    return torchfits.read_header(src, hdu=1)


def _card_past_tfields(tmp_path):
    header = _source_header(tmp_path)
    header["TUNIT3"] = "kg"
    return header


def _column_past_tfields(tmp_path):
    # The cards of a column added to a read header, whose TFIELDS stays 2.
    header = _source_header(tmp_path)
    header["TTYPE3"] = "c"
    header["TUNIT3"] = "kg"
    header["TNULL3"] = 9
    return header


def _value_comment_pairs(tmp_path):
    return {
        "TTYPE1": ("a", "first"),
        "TUNIT1": ("m", ""),
        "TNULL1": (7, ""),
        "TTYPE2": ("b", "second"),
        "TUNIT2": ("s", ""),
    }


def _two_spellings(tmp_path):
    return Header(
        [
            ("TFIELDS", 2, ""),
            ("TTYPE1", "a", ""),
            ("ttype1", "b", ""),
            ("TZERO1", 0, ""),
        ]
    )


# (columns, header, {column: (TFORM code, TZERO, TUNIT, TNULL, values)})
_CASES = {
    # a's TNULL1 = 7 and TUNIT1 = 'm' went to b, written first: b's valid
    # 7 read back as null.
    "a subset": (
        {"b": B},
        _source_header,
        {"b": ("I", None, "s", None, [7, 8, 9])},
    ),
    "reordered": (
        {"b": B, "a": A},
        _source_header,
        {
            "b": ("I", None, "s", None, [7, 8, 9]),
            "a": ("I", None, "m", 7, [1, None, 3]),
        },
    ),
    # A renamed column is not the header's: a's cards go with it.
    "renamed": (
        {"x": A, "b": B},
        _source_header,
        {
            "x": ("I", None, None, None, [1, 7, 3]),
            "b": ("I", None, "s", None, [7, 8, 9]),
        },
    ),
    # Columns all renamed: the header names none of them, so none of its
    # column cards is theirs.
    "all renamed": (
        {"x": A, "y": B},
        _source_header,
        {
            "x": ("I", None, None, None, [1, 7, 3]),
            "y": ("I", None, None, None, [7, 8, 9]),
        },
    ),
    # TUNIT3 past TFIELDS = 2, set by index for a column the header does
    # not name, annotates c, written third (it was dropped).
    "a card past TFIELDS": (
        {"a": A, "b": B, "c": B},
        _card_past_tfields,
        {
            "a": ("I", None, "m", 7, [1, None, 3]),
            "b": ("I", None, "s", None, [7, 8, 9]),
            "c": ("I", None, "kg", None, [7, 8, 9]),
        },
    ),
    # TTYPE3 names a column past TFIELDS = 2 too: c's cards were dropped,
    # in its place or not.
    "a column past TFIELDS": (
        {"a": A, "b": B, "c": C},
        _column_past_tfields,
        {
            "a": ("I", None, "m", 7, [1, None, 3]),
            "b": ("I", None, "s", None, [7, 8, 9]),
            "c": ("I", None, "kg", 9, [None, 5, 6]),
        },
    ),
    "a column past TFIELDS, moved": (
        {"c": C, "a": A, "b": B},
        _column_past_tfields,
        {
            "c": ("I", None, "kg", 9, [None, 5, 6]),
            "a": ("I", None, "m", 7, [1, None, 3]),
            "b": ("I", None, "s", None, [7, 8, 9]),
        },
    ),
    # TUNIT2, set by index, annotates the second column: it was dropped
    # when the header named column 1 only.
    "a lone name": (
        {"a": A, "b": B},
        lambda tmp_path: {"TTYPE1": "a", "TUNIT1": "m", "TNULL1": 7, "TUNIT2": "s"},
        {
            "a": ("I", None, "m", 7, [1, None, 3]),
            "b": ("I", None, "s", None, [7, 8, 9]),
        },
    ),
    # Unless the second column is the header's a: TUNIT2 then annotates no
    # written column, and goes (by position, b took a's TNULL1 = 7).
    "a lone name, moved": (
        {"b": B, "a": A},
        lambda tmp_path: {"TTYPE1": "a", "TUNIT1": "m", "TNULL1": 7, "TUNIT2": "s"},
        {
            "b": ("I", None, None, None, [7, 8, 9]),
            "a": ("I", None, "m", 7, [1, None, 3]),
        },
    ),
    # A header without names annotates the columns by position.
    "no names": (
        {"x": A, "y": B},
        lambda tmp_path: {"TUNIT1": "m", "TNULL1": 7, "TUNIT2": "s"},
        {
            "x": ("I", None, "m", 7, [1, None, 3]),
            "y": ("I", None, "s", None, [7, 8, 9]),
        },
    ),
    # TFIELDS names no column: TZERO1 is the first column's.
    "TFIELDS only": (
        {"c": U16},
        lambda tmp_path: {"TFIELDS": 1, "TZERO1": 0},
        {"c": ("J", 0, None, None, U16.tolist())},
    ),
    # TTYPE values compare without case (FITS 4.0, sec. 7.2.2).
    "another case": (
        {"b": U16, "a": U16},
        lambda tmp_path: {"TTYPE1": "A", "TTYPE2": "B", "TZERO2": 0},
        {
            "b": ("J", 0, None, None, U16.tolist()),
            "a": ("I", 32768, None, None, U16.tolist()),
        },
    ),
    # Of two spellings of TTYPE1 the writers write the later.
    "two spellings": (
        {"a": U16, "b": U16},
        _two_spellings,
        {
            "a": ("I", 32768, None, None, U16.tolist()),
            "b": ("J", 0, None, None, U16.tolist()),
        },
    ),
    # A dict of (value, comment) pairs is a header too: its TTYPE1 named
    # the column "('a', 'first')", so every column card went, the columns
    # in the header's order or not.
    "value-comment pairs": (
        {"a": A, "b": B},
        _value_comment_pairs,
        {
            "a": ("I", None, "m", 7, [1, None, 3]),
            "b": ("I", None, "s", None, [7, 8, 9]),
        },
    ),
    "value-comment pairs, moved": (
        {"b": B, "a": A},
        _value_comment_pairs,
        {
            "b": ("I", None, "s", None, [7, 8, 9]),
            "a": ("I", None, "m", 7, [1, None, 3]),
        },
    ),
    "value-comment TZEROn": (
        {"a": U16, "b": U16},
        lambda tmp_path: {"TTYPE1": ("a", ""), "TTYPE2": ("b", ""), "TZERO2": (0, "")},
        {
            "a": ("I", 32768, None, None, U16.tolist()),
            "b": ("J", 0, None, None, U16.tolist()),
        },
    ),
    "value-comment TZEROn, moved": (
        {"b": U16, "a": U16},
        lambda tmp_path: {"TTYPE1": ("a", ""), "TTYPE2": ("b", ""), "TZERO2": (0, "")},
        {
            "b": ("J", 0, None, None, U16.tolist()),
            "a": ("I", 32768, None, None, U16.tolist()),
        },
    ),
    # So is a list of cards: its tuples gave no key, so its cards went by
    # position on table.writer and on table.write with a uint16 column.
    "a list of cards": (
        {"b": B, "a": A, "u": np.array([0, 1, 65535], np.uint16)},
        lambda tmp_path: [
            ("TTYPE1", "a", ""),
            ("TUNIT1", "m", ""),
            ("TNULL1", 7, ""),
            ("TTYPE2", "b", ""),
            ("TUNIT2", "s", ""),
        ],
        {
            "b": ("I", None, "s", None, [7, 8, 9]),
            "a": ("I", None, "m", 7, [1, None, 3]),
            "u": ("I", 32768, None, None, [0, 1, 65535]),
        },
    ),
    # A repeated name: the readers call the second column COL2.
    "a repeated name": (
        {"a": U16, "COL2": U16},
        lambda tmp_path: {"TTYPE1": "b", "TTYPE2": "b", "TZERO2": 0},
        {
            "a": ("I", 32768, None, None, U16.tolist()),
            "COL2": ("J", 0, None, None, U16.tolist()),
        },
    ),
}


@pytest.mark.parametrize("how", sorted(_PATHS))
@pytest.mark.parametrize("case", sorted(_CASES))
def test_a_header_annotates_the_columns_of_its_names(tmp_path, how, case):
    columns, make_header, want = _CASES[case]
    out = str(tmp_path / "out.fits")
    _PATHS[how](out, dict(columns), make_header(tmp_path))
    header = torchfits.read_header(out, hdu=1)
    index = {header[f"TTYPE{i}"]: i for i in range(1, int(header["TFIELDS"]) + 1)}
    assert list(index) == list(columns)
    got = table.read(out, hdu=1)
    for name, (code, zero, unit, null, values) in want.items():
        i = index[name]
        # A tile-compressed table keeps the column's TFORMn as ZFORMn.
        tform = header.get(f"ZFORM{i}", header[f"TFORM{i}"])
        assert str(tform).lstrip("1") == code, name
        tzero = header.get(f"TZERO{i}")
        assert (None if tzero is None else int(tzero)) == zero, name
        assert header.get(f"TUNIT{i}") == unit, name
        assert header.get(f"TNULL{i}") == null, name
        assert got[name].to_pylist() == values, name


@pytest.mark.parametrize("how", sorted(_PATHS))
def test_a_reordered_header_writes_its_column_cards_in_column_order(tmp_path, how):
    # Renumbered in place, the cards of the column written second came
    # first: a's TNULL2 and TUNIT2 ahead of b's TUNIT1.
    out = str(tmp_path / "out.fits")
    _PATHS[how](out, {"b": B, "a": A}, _source_header(tmp_path))
    header = torchfits.read_header(out, hdu=1)
    keys = [card[0] for card in header.cards if card[0][:5] in ("TUNIT", "TNULL")]
    assert sorted(keys) == ["TNULL2", "TUNIT1", "TUNIT2"]
    assert keys[0] == "TUNIT1"
