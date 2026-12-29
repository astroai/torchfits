"""Character columns with several texts in each cell (``12A``, ``TDIM (4,3)``).

Astropy and fitsio fill a short text up with NULs. The first of them ended the
whole cell, so a read returned only the first text.
"""

import numpy as np
import pytest

import torchfits
from torchfits import table

TEXTS = [["ab", "cdef", "g"], ["h", "", "ijk"]]
ROWS = ["ab  cdefg", "h       ijk"]


@pytest.fixture(params=["tdim", "tform"])
def path(request, tmp_path):
    """The file as Astropy writes it, or with ``12A4`` and no ``TDIM``."""
    path = str(tmp_path / "texts.fits")
    table.write(path, {"t": np.array(TEXTS, "S4"), "n": np.arange(2, dtype="i4")})
    data = open(path, "rb").read()
    for row in TEXTS:
        blank = "".join(text.ljust(4) for text in row).encode()
        assert data.count(blank) == 1
        data = data.replace(blank, "".join(t.ljust(4, "\0") for t in row).encode())
    if request.param == "tform":
        data = data.replace(b"TFORM1  = '12A     '", b"TFORM1  = '12A4    '")
        data = data.replace(b"TDIM1   =", b"XDIM1   =")
        assert b"12A4" in data
    open(path, "wb").write(data)
    return path


def texts_of(path, name="t", width=4):
    """The texts of every row, from the bytes of the file."""
    cells = table.read_torch(path, hdu=1)[name].numpy()
    assert cells.dtype == np.uint8
    return [
        [bytes(text).rstrip(b" \0").decode() for text in row.reshape(-1, width)]
        for row in cells
    ]


def layout(path, column=1):
    header = torchfits.read_header(path, 1)
    return header[f"TFORM{column}"].strip(), header.get(f"TDIM{column}")


# --- reading -----------------------------------------------------------------


@pytest.mark.parametrize("mmap", [True, False])
@pytest.mark.parametrize("encoding", ["ascii", "latin-1"])
def test_a_read_returns_every_text(path, mmap, encoding):
    got = table.read(path, hdu=1, mmap=mmap, encoding=encoding)
    assert got["t"].to_pylist() == ROWS


def test_a_read_without_strip_keeps_the_blanks(path):
    got = table.read(path, hdu=1, strip=False)["t"].to_pylist()
    assert got == ["ab  cdefg   ", "h       ijk "]


def test_a_scan_returns_every_text(path):
    batches = list(table.scan(path, hdu=1, batch_size=1))
    assert [text for b in batches for text in b.to_pydict()["t"]] == ROWS


def test_where_compares_every_text(path):
    for where, rows in (("t == 'ab  cdefg'", [0]), ("t == 'ab'", [])):
        assert table.read(path, hdu=1, where=where)["n"].to_pylist() == rows
        got = [n for b in table.scan(path, hdu=1, where=where) for n in b["n"].tolist()]
        assert got == rows
        with torchfits.open(path) as hdus:
            assert hdus[1].filter(where)["n"].tolist() == rows
            assert hdus[1].materialize().filter(where)["n"].tolist() == rows


def test_the_bytes_and_the_shaped_cells_stay_as_they_are(path):
    raw = table.read(path, hdu=1, decode_bytes=False)["t"].to_pylist()
    assert raw[0] == b"ab\0\0cdefg\0\0\0"
    if layout(path)[1]:
        assert table.read(path, hdu=1, shape_cells=True)["t"].to_pylist() == TEXTS


def test_get_string_column_returns_every_text(path):
    with torchfits.open(path) as hdus:
        assert hdus[1].get_string_column("t") == ROWS
        assert hdus[1].materialize().get_string_column("t") == ROWS


def test_a_tdim_of_less_than_the_cell_still_names_the_width(path):
    data = open(path, "rb").read()
    if b"'(4,3)" not in data:
        pytest.skip("no TDIM")
    open(path, "wb").write(data.replace(b"'(4,3)", b"'(4,2)"))
    assert table.read(path, hdu=1)["t"].to_pylist() == ROWS


def test_one_text_in_a_cell_ends_at_its_nul(tmp_path):
    path = str(tmp_path / "one.fits")
    table.write(path, {"t": ["ab  cdefg"]})
    data = open(path, "rb").read()
    open(path, "wb").write(data.replace(b"ab  cdefg", b"ab\0\0cdefg"))
    assert table.read(path, hdu=1)["t"].to_pylist() == ["ab"]


# --- writing what was read ---------------------------------------------------


def _to_fits(path, out):
    with torchfits.open(path) as hdus:
        hdus[1].materialize().to_fits(out)


def _write_hdus(path, out):
    with torchfits.open(path) as hdus:
        torchfits.write(out, hdus)


def _write_torch(path, out):
    header = torchfits.read_header(path, 1)
    table.write(out, table.read_torch(path, hdu=1), header=header)


def _writer(path, out):
    with table.writer(out, header=torchfits.read_header(path, 1)) as writer:
        writer.write(table.read_torch(path, hdu=1))


@pytest.mark.parametrize("write", [_to_fits, _write_hdus, _write_torch, _writer])
def test_a_copy_keeps_the_texts(path, tmp_path, write):
    out = str(tmp_path / "copy.fits")
    write(path, out)
    assert texts_of(out) == TEXTS
    form, dim = layout(out)
    assert form in ("12A", "12A4")
    assert dim == layout(path)[1]
    assert table.read(out, hdu=1)["t"].to_pylist() == ROWS
