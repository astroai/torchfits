"""Writers take a read header's ``KEY_COMMENT`` entries as card comments.

``read(..., return_header=True)`` (and ``table.read_torch``) give each card
comment as a ``KEY_COMMENT`` entry next to ``KEY``. Handed back to a writer,
every entry was written as a ``HIERARCH KEY_COMMENT`` card -- one per card
of the source header, ``TableHDU.from_fits(...).to_fits(...)`` included --
and the cards themselves lost their comments.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

OBJECT = ("M31", "the target")


def _image_header(tmp_path):
    src = str(tmp_path / "src_image.fits")
    torchfits.write(src, torch.ones(2, 2), header={"OBJECT": OBJECT})
    data, header = torchfits.read(src, return_header=True)
    assert header["OBJECT_COMMENT"] == "the target"
    return data, header


def _table_source(tmp_path):
    src = str(tmp_path / "src_table.fits")
    torchfits.table.write(src, {"x": np.arange(3.0)}, header={"OBJECT": OBJECT})
    return src


def _check(path, hdu):
    header = torchfits.read_header(path, hdu)
    assert [c.key for c in header.cards if c.key.endswith("_COMMENT")] == []
    (card,) = [c for c in header.cards if c.key == "OBJECT"]
    assert (card.value, card.comment) == OBJECT


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
def test_an_image_header_read_back_writes_its_comments(tmp_path, compress):
    data, header = _image_header(tmp_path)
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, header=header, compress="RICE_1" if compress else False)
    _check(out, 1 if compress else 0)


@pytest.mark.parametrize("op", ["insert", "replace"])
def test_hdu_edits_write_a_read_header_s_comments(tmp_path, op):
    data, header = _image_header(tmp_path)
    out = str(tmp_path / "out.fits")
    torchfits.write(out, torch.zeros(1))
    torchfits.insert_hdu(out, torch.zeros(3), index=1)
    if op == "insert":
        torchfits.insert_hdu(out, data, index=1, header=header)
    else:
        torchfits.replace_hdu(out, 1, data, header=header)
    _check(out, 1)


@pytest.mark.parametrize(
    "writer", ["table.write", "write", "writer", "to_fits", "hdulist"]
)
def test_a_table_header_read_back_writes_its_comments(tmp_path, writer):
    src = _table_source(tmp_path)
    cols, header = torchfits.table.read_torch(src, return_header=True)
    assert header["XTENSION_COMMENT"] == "binary table extension"
    out = str(tmp_path / "out.fits")
    if writer == "table.write":
        torchfits.table.write(out, cols, header=header)
    elif writer == "write":
        torchfits.write(out, cols, header=header)
    elif writer == "writer":
        with torchfits.table.writer(out, header=header) as stream:
            stream.write(cols)
    elif writer == "to_fits":
        torchfits.TableHDU.from_fits(src, 1).to_fits(out)
    else:
        table = torchfits.TableHDU.from_fits(src, 1)
        torchfits.HDUList([torchfits.TensorHDU(torch.zeros(1)), table]).write(out)
    _check(out, 1)


def test_a_card_s_own_comment_comes_first(tmp_path):
    data, header = _image_header(tmp_path)
    header["OBJECT"] = ("M32", "edited")
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, header=header)
    (card,) = [c for c in torchfits.read_header(out).cards if c.key == "OBJECT"]
    assert (card.value, card.comment) == ("M32", "edited")


def test_a_comment_entry_without_its_card_is_a_keyword(tmp_path):
    # No NOTE card next to it: a keyword of its own, written as given.
    out = str(tmp_path / "out.fits")
    torchfits.write(out, torch.ones(2), header={"NOTE_COMMENT": "kept"})
    assert torchfits.read_header(out)["NOTE_COMMENT"] == "kept"
