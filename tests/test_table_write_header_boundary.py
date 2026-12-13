"""``table.write`` keeps ``header=`` to the write boundary on every path.

With ``schema=`` (and for ASCII tables, unsigned or quantized columns and
logical nulls) ``header=`` went to the native writer unfiltered, where
``write()`` drops the cards the writer derives: a header copied from another
table renamed the new columns (``TTYPEn``) and kept cards for columns the
table lacks, and HISTORY / COMMENT cards were written twice, once as value
cards (``HISTORY = 'h1'``).

The boundary also drops an ASCII table's ``TBCOLn`` (a copy moved the new
fields and they read as other numbers) and a tile-compressed table's
``ZTABLE`` / ``ZFORMn`` / ``ZCTYPn`` / ``ZTILELEN`` (a copy made the new
file unreadable).
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits
from torchfits import Header

PATHS = pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"schema": {"a": {"format": "J"}}},
        {"table_type": "ascii"},
        {"data": {"a": np.arange(3, dtype=np.uint16)}},
    ],
    ids=["plain", "schema", "ascii", "unsigned"],
)


def _write(path, header, kwargs):
    kwargs = dict(kwargs)
    data = kwargs.pop("data", {"a": np.arange(3, dtype=np.int32)})
    torchfits.table.write(path, data, header=header, **kwargs)


def _copied_header(tmp_path):
    src = str(tmp_path / "src.fits")
    torchfits.table.write(src, {"z": np.arange(3, dtype=np.int16), "w": np.arange(3.0)})
    return torchfits.read_header(src, hdu=1)


@PATHS
def test_a_copied_table_header_does_not_rename_columns(tmp_path, kwargs):
    path = str(tmp_path / "t.fits")
    _write(path, _copied_header(tmp_path), kwargs)
    header = torchfits.read_header(path, hdu=1)
    assert header["TTYPE1"] == "a"
    assert "TTYPE2" not in header and "TFORM2" not in header
    assert torchfits.table.read(path).to_pydict() == {"a": [0, 1, 2]}


@PATHS
def test_table_history_and_comment_cards_are_written_once(tmp_path, kwargs):
    header = Header()
    header["OBSERVER"] = "x"
    header["HISTORY"] = "h1"
    header["HISTORY"] = "h2"
    header["COMMENT"] = "c1"
    path = str(tmp_path / "t.fits")
    _write(path, header, kwargs)
    cards = [
        (c.key, c.value)
        for c in torchfits.read_header(path, hdu=1).cards
        if c.key in ("OBSERVER", "HISTORY", "COMMENT")
    ]
    assert cards == [
        ("OBSERVER", "x"),
        ("HISTORY", "h1"),
        ("HISTORY", "h2"),
        ("COMMENT", "c1"),
    ]


def test_a_copied_ascii_header_does_not_move_the_fields(tmp_path):
    src = str(tmp_path / "src.fits")
    torchfits.table.write(
        src,
        {"name": np.array(["abcdefgh", "ijklmnop"]), "x": np.array([1.5, 2.5])},
        table_type="ascii",
    )
    new = {"a": np.array([7, 8], dtype=np.int32), "b": np.array([3.25, 4.25])}
    plain, copied = str(tmp_path / "plain.fits"), str(tmp_path / "copied.fits")
    torchfits.table.write(plain, new, table_type="ascii")
    torchfits.table.write(
        copied, new, table_type="ascii", header=torchfits.read_header(src, hdu=1)
    )
    expected = torchfits.read_header(plain, hdu=1)
    header = torchfits.read_header(copied, hdu=1)
    for key in ("TBCOL1", "TBCOL2"):
        assert header[key] == expected[key]
    assert torchfits.table.read(copied).to_pydict() == {"a": [7, 8], "b": [3.25, 4.25]}


@pytest.mark.parametrize(
    "kwargs", [{}, {"schema": {"x": {"format": "D"}}}], ids=["plain", "schema"]
)
def test_a_compressed_table_header_keeps_the_file_readable(tmp_path, kwargs):
    src = str(tmp_path / "src.fits")
    torchfits.table.write(
        src, {"a": np.arange(100, dtype=np.int32), "b": np.arange(100.0)}, compress=True
    )
    copied = torchfits.read_header(src, hdu=1)
    assert copied.get("ZTABLE") is True
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"x": np.arange(3.0)}, header=copied, **kwargs)
    header = torchfits.read_header(path, hdu=1)
    assert not [k for k in header.keys() if str(k).startswith("Z")]
    assert torchfits.table.read(path).to_pydict() == {"x": [0.0, 1.0, 2.0]}
