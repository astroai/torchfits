"""A header given as ``(value, comment)`` pairs or as a list of cards is read
like any other.

The helpers that read or drop cards before the write boundary read a dict's
values as given and called ``keys()`` on a list. Under ``{"BITPIX": (16,
"..."), "BSCALE": (0.5, "..."), "BZERO": (100.0, "...")}`` the stale scale
cards of a quantized source stayed over float pixels, which read back as
``100 + 0.5 * x``; a ``BLANK`` pair over uint16 pixels named pixel 32768
instead of pixel 0; a ``TZEROn`` pair did not set the column's offset. A
list of cards made float images, ASCII and quantized tables fail with
``'list' object has no attribute 'keys'``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
import torchfits.table as table
from torchfits.hdu import Card

FORMS = ["pairs", "tuples", "cards"]


def _header(cards, form):
    if form == "pairs":
        return {key: (value, comment) for key, value, comment in cards}
    if form == "tuples":
        return [(key, value, comment) for key, value, comment in cards]
    return [Card(key, value, comment) for key, value, comment in cards]


@pytest.mark.parametrize("form", FORMS)
def test_stale_scale_cards_leave_float_pixels_unscaled(tmp_path, form):
    path = str(tmp_path / "f.fits")
    pixels = torch.tensor([[0.0, 1.5], [3.0, 4.5]])
    stale = [
        ("BITPIX", 16, "source storage"),
        ("BSCALE", 0.5, "factor"),
        ("BZERO", 100.0, "offset"),
    ]
    torchfits.write(path, pixels, header=_header(stale, form))
    assert torchfits.read(path).tolist() == pixels.tolist()
    assert "BSCALE" not in torchfits.read_header(path)


@pytest.mark.parametrize("form", FORMS)
def test_a_blank_in_pixel_values_becomes_the_stored_code(tmp_path, form):
    path = str(tmp_path / "u.fits")
    pixels = torch.tensor([[0, 1], [32768, 65535]], dtype=torch.int32).to(torch.uint16)
    torchfits.write(path, pixels, header=_header([("BLANK", 0, "null")], form))
    header = torchfits.read_header(path)
    assert (header["BLANK"], header.comments("BLANK")) == (-32768, ["null"])
    back = torchfits.read(path).flatten().tolist()
    assert np.isnan(back[0]) and back[1:] == [1.0, 32768.0, 65535.0]


@pytest.mark.parametrize("stream", [False, True], ids=["write", "writer"])
@pytest.mark.parametrize("form", FORMS)
def test_a_tzero_sets_the_offset_of_its_column(tmp_path, form, stream):
    path = str(tmp_path / "t.fits")
    values = [0, 1, 32768, 65535]
    data = {"c": np.array(values, np.uint16)}
    header = _header([("TZERO1", 0, "no offset")], form)
    if stream:
        with table.writer(path, header=header) as out:
            out.write(data)
    else:
        table.write(path, data, header=header)
    header = torchfits.read_header(path, hdu=1)
    assert (header["TZERO1"], header["TFORM1"]) == (0, "J")
    assert table.read(path).column("c").to_pylist() == values


@pytest.mark.parametrize("form", ["tuples", "cards"])
@pytest.mark.parametrize("kind", ["image", "int16", "ascii", "quantize"])
def test_a_list_header_reaches_every_writer(tmp_path, form, kind):
    path = str(tmp_path / "l.fits")
    header = _header([("OBJECT", "M31", "the target")], form)
    columns = {"a": np.arange(3.0)}
    if kind == "image":
        torchfits.write(path, torch.ones(2, 2), header=header)
    elif kind == "int16":
        torchfits.write(path, torch.ones(2, 2, dtype=torch.int16), header=header)
    elif kind == "ascii":
        table.write(path, columns, header=header, table_type="ascii")
    else:
        table.write(path, columns, header=header, quantize={"a": "robust"})
    written = torchfits.read_header(path, hdu=0 if kind in ("image", "int16") else 1)
    assert (written["OBJECT"], written.comments("OBJECT")) == ("M31", ["the target"])


@pytest.mark.parametrize("comment", [None, 5], ids=["none", "int"])
@pytest.mark.parametrize("kind", ["image", "table"])
def test_a_card_whose_comment_is_not_text_is_written(tmp_path, kind, comment):
    """A Card is read as its (key, value, comment) tuple is: a None comment
    is none and a number is its text (the writers failed with
    std::bad_cast)."""
    path = str(tmp_path / "c.fits")
    data = torch.ones(2) if kind == "image" else {"a": np.arange(2)}
    torchfits.write(path, data, header=[Card("OBJECT", "M31", comment)])
    header = torchfits.read_header(path, hdu=0 if kind == "image" else 1)
    assert header["OBJECT"] == "M31"
    assert header.comments("OBJECT") == ["" if comment is None else str(comment)]


def test_commentary_cards_in_a_list_take_one_card_per_line(tmp_path):
    """As ``append`` and the dict form write them: a list of lines is one
    card per line and a number is its text (the writers refused both)."""
    path = str(tmp_path / "h.fits")
    torchfits.write(
        path,
        torch.ones(2),
        header=[
            ("HISTORY", ["a", "b"], ""),
            Card("COMMENT", 5, ""),
            ("HISTORY", "c", ""),
        ],
    )
    header = torchfits.read_header(path)
    assert header.get_history() == ["a", "b", "c"]
    assert "5" in header.get_comment()


@pytest.mark.parametrize("how", ["dict", "setitem", "update"])
def test_a_none_comment_in_a_pair_is_no_comment(how):
    from torchfits.hdu import Header

    entries = {"HISTORY": (None, "text"), "OBJECT": ("M31", None), "N": (1, 2)}
    if how == "dict":
        header = Header(entries)
    else:
        header = Header()
        for key, value in entries.items():
            if how == "setitem":
                header[key] = value
            else:
                header.update({key: value})
    assert [c for c in header.cards if c.key == "HISTORY"] == [
        Card("HISTORY", None, "text")
    ]
    assert header.comments("OBJECT") == [""]  # was "None"
    assert header["N"] == 1 and header.comments("N") == ["2"]
