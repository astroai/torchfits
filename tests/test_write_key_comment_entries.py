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


# A writer that drops cards before the write boundary (the old storage's
# BITPIX/BSCALE/BZERO under new pixels, TDIMn in an ASCII table, a quantized
# column's TNULLn, the cards random groups derive) left their entries without
# a card to fold into, written as cards of their own.


def _scaled_image(tmp_path):
    # int16 storage with BSCALE/BZERO: read() returns the physical floats.
    src = str(tmp_path / "scaled.fits")
    torchfits.write(
        src,
        torch.arange(16, dtype=torch.int16).reshape(4, 4),
        header={
            "BSCALE": (0.5, "linear factor"),
            "BZERO": (100.0, "zero point"),
            "OBJECT": OBJECT,
        },
    )
    data, header = torchfits.read(src, return_header=True)
    assert data.dtype == torch.float32
    assert header["BSCALE_COMMENT"] == "linear factor"
    return data, header


def _unsigned_image_as_floats(tmp_path):
    src = str(tmp_path / "unsigned.fits")
    pixels = torch.arange(16, dtype=torch.int32).reshape(4, 4).to(torch.uint16)
    torchfits.write(src, pixels, header={"OBJECT": OBJECT})
    data, header = torchfits.read(src, return_header=True)
    assert data.dtype == torch.uint16 and "BITPIX_COMMENT" in header
    return data.to(torch.float32) * 1.5, header


@pytest.mark.parametrize("source", ["scaled", "unsigned"])
@pytest.mark.parametrize(
    "writer", ["write", "compressed", "hdulist", "insert", "replace"]
)
def test_new_pixels_under_a_read_header_leave_no_comment_cards(
    tmp_path, source, writer
):
    make = _scaled_image if source == "scaled" else _unsigned_image_as_floats
    data, header = make(tmp_path)
    out = str(tmp_path / "out.fits")
    hdu = 0
    if writer == "write":
        torchfits.write(out, data, header=header)
    elif writer == "compressed":
        torchfits.write(out, data, header=header, compress="GZIP_1")
        hdu = 1
    elif writer == "hdulist":
        torchfits.HDUList([torchfits.TensorHDU(data, header=header)]).write(out)
    else:
        torchfits.write(out, torch.zeros(1))
        torchfits.insert_hdu(out, torch.zeros(3), index=1)
        if writer == "insert":
            torchfits.insert_hdu(out, data, index=1, header=header)
        else:
            torchfits.replace_hdu(out, 1, data, header=header)
        hdu = 1
    _check(out, hdu)
    assert torch.equal(torchfits.read(out, hdu=hdu), data)


@pytest.mark.parametrize("writer", ["table.write", "writer"])
@pytest.mark.parametrize("case", ["ascii", "quantize"])
def test_a_table_card_the_writer_drops_takes_its_comment_entry(tmp_path, writer, case):
    src = str(tmp_path / "src.fits")
    torchfits.table.write(
        src,
        {"v": np.zeros((3, 2, 2), np.float32), "f": np.arange(3, dtype=np.float32)},
        header={"OBJECT": OBJECT},
    )
    # The writers give a float column no TNULLn; a file may carry one.
    torchfits.update_header(src, {"TNULL2": (7, "null code")}, hdu=1)
    cols, header = torchfits.table.read_torch(src, return_header=True)
    assert header["TNULL2_COMMENT"] == "null code"
    # The entry read() gives for a TDIM1 card with a comment.
    header["TDIM1_COMMENT"] = "cell shape"
    if case == "ascii":
        # An ASCII table has no TDIMn: f's is dropped (with a warning). v's
        # TDIM1 goes with v, which is not written.
        header["TDIM2"] = "(1)"
        header["TDIM2_COMMENT"] = "cell shape"
        data, options = {"f": cols["f"]}, {"table_type": "ascii"}
    else:
        # The quantizer writes its own null code: TNULL2 is dropped.
        data, options = dict(cols), {"quantize": {"f": "robust"}}
    out = str(tmp_path / "out.fits")
    with pytest.warns(UserWarning, match="TDIM" if case == "ascii" else "TNULL2"):
        if writer == "table.write":
            torchfits.table.write(out, data, header=header, **options)
        else:
            with torchfits.table.writer(out, header=header, **options) as stream:
                stream.write(data)
    _check(out, 1)


def test_random_groups_under_an_image_s_read_header_leave_no_comment_cards(
    tmp_path,
):
    from torchfits.hdu import RandomGroups

    _, header = _image_header(tmp_path)
    assert "SIMPLE_COMMENT" in header
    groups = RandomGroups(
        torch.arange(12, dtype=torch.float32).reshape(3, 2, 2),
        torch.arange(6, dtype=torch.float32).reshape(3, 2),
        ("UU", "VV"),
    )
    out = str(tmp_path / "out.fits")
    torchfits.write(out, groups, header=header)
    _check(out, 0)


@pytest.mark.parametrize("edit", ["drop", "select"])
def test_a_table_hdu_with_columns_renumbered_keeps_each_comment_on_its_column(
    tmp_path, edit
):
    # to_fits renumbered the column cards of TableHDU.from_fits's header
    # before its entries were folded: TUNIT3's entry came out as a card of
    # its own, and column b's unit (now TUNIT1) took column a's comment.
    src = str(tmp_path / "src.fits")
    torchfits.table.write(
        src,
        {"a": np.arange(3.0), "b": np.arange(3), "c": np.arange(3, dtype=np.int16)},
        header={
            "TUNIT1": ("m", "unit a"),
            "TUNIT2": ("kg", "unit b"),
            "TUNIT3": ("s", "unit c"),
            "TNULL3": (7, "null c"),
        },
    )
    hdu = torchfits.TableHDU.from_fits(src, 1)
    hdu = hdu.drop_columns(["a"]) if edit == "drop" else hdu.select(["c", "b"])
    out = str(tmp_path / "out.fits")
    hdu.to_fits(out)
    header = torchfits.read_header(out, 1)
    assert [c.key for c in header.cards if c.key.endswith("_COMMENT")] == []
    index = {header[f"TTYPE{i}"]: i for i in (1, 2)}
    assert {
        name: (header[f"TUNIT{i}"], header.comments(f"TUNIT{i}"))
        for name, i in index.items()
    } == {"b": ("kg", ["unit b"]), "c": ("s", ["unit c"])}
    tnull = f"TNULL{index['c']}"
    assert (header[tnull], header.comments(tnull)) == (7, ["null c"])


@pytest.mark.parametrize("payload", ["list", "hdulist"])
def test_a_compressed_write_folds_a_skipped_empty_primary_s_entries(tmp_path, payload):
    # A compressed write skips an empty primary and replays its header on
    # the primary it writes: that header went out as given, every entry of
    # a read header as a card of its own.
    src = str(tmp_path / "src.fits")
    image = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    torchfits.write(src, [torch.empty(0), image], header={"OBJECT": OBJECT})
    _, primary = torchfits.read(src, hdu=0, return_header=True)
    assert primary["OBJECT_COMMENT"] == "the target"
    out = str(tmp_path / "out.fits")
    if payload == "list":
        torchfits.write(out, [torch.empty(0), image], header=primary, compress="GZIP_1")
    else:
        # A header-only HDU takes no NAXIS cards (nor their entries).
        cards = {k: v for k, v in primary.items() if not k.startswith("NAXIS")}
        hdus = torchfits.HDUList(
            [torchfits.TensorHDU(header=cards), torchfits.TensorHDU(image)]
        )
        torchfits.write(out, hdus, compress="GZIP_1")
    _check(out, 0)
    assert torch.equal(torchfits.read(out, hdu=1), image)


@pytest.mark.parametrize(
    "key", ["HIERARCH OBJECT", "OBJECT  "], ids=["hierarch", "padded"]
)
def test_an_entry_leaves_the_first_card_s_own_comment(tmp_path, key):
    # The entry went onto the later spelling of OBJECT, whose update (in
    # place, on the first card) replaced the comment the first card gives.
    # The first card's own comment comes first, and the entry goes.
    from torchfits import Header

    cards = [
        ("OBJECT", "M31", "own"),
        (key, "M33", ""),
        ("OBJECT_COMMENT", "entry", ""),
    ]
    out = str(tmp_path / "out.fits")
    torchfits.write(out, torch.zeros(2, 2), header=Header(cards))
    header = torchfits.read_header(out)
    assert (header["OBJECT"], header.comments("OBJECT")) == ("M33", ["own"])
    assert "OBJECT_COMMENT" not in header


@pytest.mark.parametrize(
    "cards",
    [
        [("OBS", "x", ""), ("OBS_COMMENT", "a real value", "real kw")],
        [("OBS", "x", ""), ("HIERARCH OBS_COMMENT", "a real value", "")],
        [("OBS", "x", ""), ("OBS_COMMENT  ", "a real value", "")],
        [
            ("HIERARCH ESO OBS NAME", "n", ""),
            ("HIERARCH ESO OBS NAME_COMMENT", "a real value", ""),
        ],
    ],
    ids=["own-comment", "hierarch", "padded", "eso"],
)
@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
def test_a_real_key_comment_keyword_is_written_back(tmp_path, cards, compress):
    # Only a card spelled as read(..., return_header=True) spells an entry,
    # with no comment of its own, is the comment of its card. A real
    # OBS_COMMENT keyword -- with its comment, as read_header gives it, or
    # spelled with a HIERARCH token or padding -- was taken for the comment
    # of OBS and left the file.
    from torchfits import Header

    out = str(tmp_path / "out.fits")
    torchfits.write(
        out,
        torch.zeros(2, 2),
        header=Header(cards),
        compress="RICE_1" if compress else False,
    )
    header = torchfits.read_header(out, 1 if compress else 0)
    (base, _, comment), (key, value, _) = cards
    assert header[key.replace("HIERARCH ", "").strip()] == value
    assert header.comments(base.replace("HIERARCH ", "")) == [comment]


@pytest.mark.parametrize(
    "how", ["image", "compressed", "hdulist", "table", "writer", "insert"]
)
def test_a_stale_entry_beside_a_commented_card_goes(tmp_path, how):
    # header[key] = (value, comment) on a header from read(...,
    # return_header=True) leaves the old comment as the OBJECT_COMMENT
    # entry. It was written as a HIERARCH OBJECT_COMMENT card beside the
    # card's new comment.
    data, header = _image_header(tmp_path)
    header["OBJECT"] = ("M33", "new target")
    out = str(tmp_path / "out.fits")
    table = {"x": np.arange(3.0)}
    if how == "image":
        torchfits.write(out, data, header=header)
    elif how == "compressed":
        torchfits.write(out, data, header=header, compress="RICE_1")
    elif how == "hdulist":
        torchfits.write(
            out, torchfits.HDUList([torchfits.TensorHDU(data, header=header)])
        )
    elif how == "table":
        torchfits.table.write(out, table, header=header)
    elif how == "writer":
        with torchfits.table.writer(out, header=header) as writer:
            writer.write(table)
    else:
        torchfits.write(out, torch.zeros(1))
        torchfits.insert_hdu(out, data, index=1, header=header)
    back = torchfits.read_header(out, 0 if how in ("image", "hdulist") else 1)
    assert [c.key for c in back.cards if c.key.endswith("_COMMENT")] == []
    assert (back["OBJECT"], back.comments("OBJECT")) == ("M33", ["new target"])


def test_a_read_header_updated_from_read_header_writes_no_entry(tmp_path):
    from torchfits import Header

    data, header = _image_header(tmp_path)
    merged = Header(header)
    merged.update(torchfits.read_header(str(tmp_path / "src_image.fits")))
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, header=merged)
    _check(out, 0)


def test_a_stale_entry_of_a_long_string_goes(tmp_path):
    src = str(tmp_path / "src.fits")
    torchfits.write(src, torch.ones(2), header={"LONGKEY": ("L" * 150, "long comment")})
    data, header = torchfits.read(src, return_header=True)
    assert header["LONGKEY_COMMENT"] == "long comment"
    header["LONGKEY"] = ("M" * 150, "own")
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, header=header)
    back = torchfits.read_header(out)
    assert [c.key for c in back.cards if c.key.endswith("_COMMENT")] == []
    assert back["LONGKEY"] == "M" * 150
    assert back.comments("LONGKEY") == ["own"]
