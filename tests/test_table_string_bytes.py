"""A string column given as bytes is written as text under a character format.

``read_torch`` returns a string column as a ``(rows, w)`` uint8 byte matrix
(torch has no strings). Written under a character format -- its ``schema=``
format, or the ``TFORMn`` of the header it was read with (a binary ``wA``,
an ASCII ``Aw``) -- the matrix is text, on every writer: ``table.write``,
``torchfits.write``, ``table.writer`` and an ``HDUList``, to a binary or an
ASCII table. 1.4.0 wrote it as a ``wB`` byte vector (an ASCII table refused
it: "ASCII tables hold one value per cell"), so a table read with
``read_torch`` and written back under its header lost its strings; the
``HDUList`` path kept a binary ``wA`` column but wrote an ASCII ``A1`` field
as a byte. Bytes that are not printable ASCII stay bytes under a header's
format.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import torchfits  # noqa: E402
import torchfits.table as table  # noqa: E402

TEXT = ["abc", "de"]
LETTERS = ["x", "y"]


def _source(path, table_type):
    ascii_table = table_type == "ascii"
    table.write(
        path,
        {
            "s": np.array(TEXT),
            "c": np.array(LETTERS),
            "k": np.int16([1, 2]),
        },
        schema={
            "s": {"format": "A8" if ascii_table else "8A"},
            "c": {"format": "A1" if ascii_table else "1A"},
        },
        table_type=table_type,
    )


def _write(how, path, data, header, table_type):
    if how == "table.write":
        table.write(path, data, header=header, table_type=table_type)
    elif how == "torchfits.write":
        torchfits.write(path, data, header=header)
    else:
        with table.writer(path, header=header, table_type=table_type) as stream:
            stream.write(data)


@pytest.mark.parametrize("source_type", ["binary", "ascii"])
@pytest.mark.parametrize(
    "how, table_type",
    [
        ("table.write", "binary"),
        ("table.write", "ascii"),
        ("torchfits.write", "binary"),
        ("table.writer", "binary"),
        ("table.writer", "ascii"),
    ],
)
def test_read_torch_strings_written_under_their_header_are_text(
    tmp_path, source_type, how, table_type
):
    src = str(tmp_path / "src.fits")
    _source(src, source_type)
    data = table.read_torch(src)
    assert data["s"].dtype == torch.uint8 and tuple(data["s"].shape) == (2, 8)
    out = str(tmp_path / "out.fits")
    _write(how, out, data, torchfits.read_header(src, 1), table_type)
    got = table.read(out)
    assert got.column("s").to_pylist() == TEXT
    assert got.column("c").to_pylist() == LETTERS
    cards = torchfits.read_header(out, 1)
    if table_type == "ascii":
        assert (cards["TFORM1"], cards["TFORM2"]) == ("A8", "A1")
    else:
        assert (cards["TFORM1"], cards["TFORM2"]) == ("8A", "1A")


@pytest.mark.parametrize("source_type", ["binary", "ascii"])
def test_an_hdulist_writes_strings_as_text(tmp_path, source_type):
    src = str(tmp_path / "src.fits")
    _source(src, source_type)
    out = str(tmp_path / "out.fits")
    with torchfits.open(src) as hdul:
        hdul.write(out)
    got = table.read(out)
    assert got.column("s").to_pylist() == TEXT
    assert got.column("c").to_pylist() == LETTERS


def test_a_schema_character_format_takes_a_byte_matrix(tmp_path):
    path = str(tmp_path / "t.fits")
    data = np.frombuffer(b"abc de  ", np.uint8).reshape(2, 4)
    table.write(path, {"s": data}, schema={"s": {"format": "4A"}})
    assert table.read(path).column("s").to_pylist() == ["abc", "de"]


def test_bytes_that_are_no_text_stay_bytes_under_a_header_format(tmp_path):
    path = str(tmp_path / "t.fits")
    data = np.array([[200, 1], [2, 3]], np.uint8)
    table.write(path, {"s": data}, header={"TTYPE1": "s", "TFORM1": "2A"})
    assert torchfits.read_header(path, 1)["TFORM1"] == "2B"
    assert table.read(path).column("s").to_pylist() == [[200, 1], [2, 3]]


@pytest.mark.parametrize("op", ["append_rows", "insert_rows", "update_rows"])
def test_a_row_mutation_takes_read_torch_strings(tmp_path, op):
    # They failed ("Column 'k' has 2 rows, expected 1").
    path = str(tmp_path / "t.fits")
    _source(path, "binary")
    rows = table.read_torch(path)
    if op == "append_rows":
        table.append_rows(path, rows)
    elif op == "insert_rows":
        table.insert_rows(path, rows, row=0)
    else:
        table.update_rows(path, rows, row_slice=(0, 2))
    expected = TEXT if op == "update_rows" else TEXT + TEXT
    assert table.read(path).column("s").to_pylist() == expected


def test_a_column_write_takes_a_byte_matrix_under_a_character_format(tmp_path):
    # Both failed ("string dtype is not supported").
    path = str(tmp_path / "t.fits")
    _source(path, "binary")
    table.insert_column(
        path, "t", np.frombuffer(b"abcdefgh", np.uint8).reshape(2, 4), format="4A"
    )
    table.replace_column(
        path, "s", np.frombuffer(b"abcdefghijklmnop", np.uint8).reshape(2, 8)
    )
    got = table.read(path)
    assert got.column("t").to_pylist() == ["abcd", "efgh"]
    assert got.column("s").to_pylist() == ["abcdefgh", "ijklmnop"]
