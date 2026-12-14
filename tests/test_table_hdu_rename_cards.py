"""``TableHDU.rename_column`` renames the header column that is the column.

The writers give a column the cards of the header column of its name: a
``TTYPEn`` past the header's ``TFIELDS`` too (a column added to a header read
from a file), matched without case or outer blanks when that singles out one
column. ``rename_column`` renamed only a ``TTYPEn`` of 1 to ``TFIELDS`` that
spelled the name exactly, so such a column lost its ``TUNITn`` and ``TNULLn``
when renamed, though the docs give ``rename_column`` as the way to keep them.
"""

import numpy as np
import pytest

import torchfits
import torchfits.table as table
from torchfits import Header
from torchfits.hdu import HDUList, TableHDU, TensorHDU


def _inserted(out, hdu):
    torchfits.write(out, np.zeros((2, 2), np.float32))
    torchfits.insert_hdu(out, hdu, index=1)


def _replaced(out, hdu):
    table.write(out, {"x": np.arange(3, dtype=np.int32)})
    torchfits.replace_hdu(out, 1, hdu)


_WRITERS = {
    "to_fits": lambda o, hdu: hdu.to_fits(o),
    "hdulist": lambda o, hdu: HDUList([TensorHDU(header=Header()), hdu]).write(o),
    "insert-hdu": _inserted,
    "replace-hdu": _replaced,
}


def _cards(path, index):
    header = torchfits.read_header(path, hdu=1)
    return tuple(header.get(f"{key}{index}") for key in ("TTYPE", "TUNIT", "TNULL"))


def _with_column_past_tfields(tmp_path):
    src = str(tmp_path / "src.fits")
    table.write(src, {"a": np.array([1, 2, 3], np.int16)}, schema={"a": {"unit": "m"}})
    header = torchfits.read_header(src, hdu=1)  # TFIELDS = 1
    header["TTYPE2"] = "c"
    header["TUNIT2"] = "kg"
    header["TNULL2"] = 9
    columns = {"a": np.array([1, 2, 3], np.int16), "c": np.array([9, 5, 6], np.int16)}
    return TableHDU(columns, header=header)


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_column_named_past_tfields_keeps_its_cards_renamed(tmp_path, how):
    out = str(tmp_path / "out.fits")
    _WRITERS[how](out, _with_column_past_tfields(tmp_path).rename_column("c", "z"))
    assert _cards(out, 2) == ("z", "kg", 9)
    assert table.read(out, hdu=1)["z"].to_pylist() == [None, 5, 6]
    assert _cards(out, 1) == ("a", "m", None)


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_column_before_one_named_past_tfields_keeps_its_cards(tmp_path, how):
    out = str(tmp_path / "out.fits")
    _WRITERS[how](out, _with_column_past_tfields(tmp_path).rename_column("a", "x"))
    assert _cards(out, 1) == ("x", "m", None)
    assert _cards(out, 2) == ("c", "kg", 9)


@pytest.mark.parametrize("how", sorted(_WRITERS))
def test_a_column_named_in_another_case_keeps_its_cards_renamed(tmp_path, how):
    out = str(tmp_path / "out.fits")
    header = Header(
        [
            ("TFIELDS", 1, ""),
            ("TTYPE1", "A", ""),
            ("TUNIT1", "m", ""),
            ("TNULL1", 9, ""),
        ]
    )
    hdu = TableHDU({"a": np.array([9, 5, 6], np.int16)}, header=header)
    _WRITERS[how](out, hdu.rename_column("a", "x"))
    assert _cards(out, 1) == ("x", "m", 9)
    assert table.read(out, hdu=1)["x"].to_pylist() == [None, 5, 6]


def test_renaming_leaves_the_other_columns_header_names_alone(tmp_path):
    header = Header(
        [
            ("TFIELDS", 2, ""),
            ("TTYPE1", "a", ""),
            ("TUNIT1", "m", ""),
            ("TTYPE2", "b", ""),
        ]
    )
    columns = {"a": np.array([1, 2], np.int16), "b": np.array([3, 4], np.int16)}
    renamed = TableHDU(columns, header=header).rename_column("b", "y")
    assert renamed.header["TTYPE1"] == "a"
    assert renamed.header["TTYPE2"] == "y"
    assert renamed.header["TUNIT1"] == "m"
