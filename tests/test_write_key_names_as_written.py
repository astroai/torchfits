"""Header cards are picked by the keyword the native writers write them as.

The writers strip a key, upper-case it and drop a leading ``HIERARCH``
token, so ``"bzero"``, ``"BZERO   "`` and ``"HIERARCH BZERO"`` all write the
``BZERO`` card. The write boundary dropped the cards it owns under the bare
spelling only: a ``"HIERARCH ZNAXIS1"`` card reshaped a compressed image,
``"HIERARCH ZCMPTYPE"`` left the file unreadable, ``"HIERARCH TSCAL1"``
rescaled a column, and a stale BZERO or BSCALE so spelled shifted or scaled
every pixel.
"""

import numpy as np
import pytest
import torch

import torchfits


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("HIERARCH ZNAXIS1", 2),
        ("HIERARCH ZCMPTYPE", "GZIP_1"),
        ("HIERARCH ZBITPIX", 32),
        ("HIERARCH TFORM1", "1J"),
        ("HIERARCH TTYPE1", "FOO"),
        ("HIERARCH NAXIS1", 5),
        ("HIERARCH CHECKSUM", "x"),
    ],
)
@pytest.mark.parametrize("compress", [False, True])
def test_a_hierarch_spelled_structural_card_is_dropped(tmp_path, key, value, compress):
    image = torch.arange(12, dtype=torch.int16).reshape(3, 4)
    out = str(tmp_path / "out.fits")
    torchfits.write(out, image, header={key: value, "OBJECT": "M31"}, compress=compress)
    hdu = 1 if compress else 0
    assert torch.equal(torchfits.read(out, hdu=hdu), image)
    header = torchfits.read_header(out, hdu=hdu)
    assert header["OBJECT"] == "M31"
    assert header.get(key.removeprefix("HIERARCH ")) != value


def test_a_hierarch_spelled_column_scale_card_does_not_rescale(tmp_path):
    out = str(tmp_path / "t.fits")
    column = np.arange(3, dtype=np.int16)
    torchfits.table.write(out, {"a": column}, header={"HIERARCH TSCAL1": 10.0})
    assert np.asarray(torchfits.table.read(out)["a"]).tolist() == column.tolist()


def test_a_hierarch_spelled_annotation_past_the_last_column_is_dropped(tmp_path):
    out = str(tmp_path / "t.fits")
    data = {"a": np.arange(3, dtype=np.int16), "b": np.arange(3, dtype=np.int32)}
    torchfits.table.write(out, data, header={"HIERARCH TNULL3": 5})
    assert "TNULL3" not in torchfits.read_header(out, hdu=1)


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize(
    ("data", "header"),
    [
        (
            torch.tensor([[7, 100, -5, 40000]], dtype=torch.int32),
            {"BITPIX": 16, "HIERARCH BZERO": 32768.0},
        ),
        (torch.tensor([[-128, -1, 0, 127]], dtype=torch.int8), {"HIERARCH BZERO": 0.0}),
        (
            torch.tensor([[-128, -1, 0, 127]], dtype=torch.int8),
            {"HIERARCH BSCALE": 2.0},
        ),
    ],
    ids=["promoted-int32", "int8-bzero", "int8-bscale"],
)
def test_a_hierarch_spelled_stale_scale_card_is_dropped(
    tmp_path, data, header, compress
):
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, header=header, compress=compress)
    assert torchfits.read(out, hdu=1 if compress else 0).tolist() == data.tolist()


def test_a_hierarch_spelled_stale_bscale_leaves_floats_unscaled(tmp_path):
    floats = torch.tensor([[1.5, 2.5, -3.0, 4.0]])
    out = str(tmp_path / "out.fits")
    torchfits.write(out, floats, header={"BITPIX": 16, "HIERARCH BSCALE": 2.0})
    assert torchfits.read(out).tolist() == floats.tolist()


@pytest.mark.parametrize("key", ["blank", "Blank", "BLANK   ", "HIERARCH BLANK"])
@pytest.mark.parametrize("dtype", [torch.uint16, torch.int8])
@pytest.mark.parametrize("compress", [False, True])
def test_blank_in_any_key_spelling_marks_the_pixel(tmp_path, key, dtype, compress):
    # A BLANK given in the pixels' values is stored as their stored code;
    # spelled otherwise it was written unconverted and matched no pixel.
    values = [0, 7, 100]
    out = str(tmp_path / "out.fits")
    torchfits.write(
        out, torch.tensor([values], dtype=dtype), header={key: 7}, compress=compress
    )
    got = torchfits.read(out, hdu=1 if compress else 0).flatten()
    assert torch.isnan(got[1]) and got[[0, 2]].tolist() == [0.0, 100.0]


@pytest.mark.parametrize("how", ["write", "writer"])
def test_int_to_float_applies_a_hierarch_spelled_scale_card_once(tmp_path, how):
    # Applied once into the float values, and dropped from the float image:
    # kept there, it scaled the values again on read (and the streamed
    # writer failed to compress).
    raw = torch.tensor([[7, 100, 300, -5]], dtype=torch.int16)
    header = {"HIERARCH BSCALE": 3.0, "OBJECT": "M31"}
    path = tmp_path / "scaled.fits"
    options = {"compress": "RICE_1", "int_to_float": True, "quantize_level": -0.01}
    if how == "write":
        torchfits.write(str(path), raw, header=header, **options)
    else:
        with torchfits.image.writer(
            path, raw.shape, raw.dtype, header=header, **options
        ) as w:
            w.write(raw)
    names = set(torchfits.read_header(str(path), 1))
    assert "OBJECT" in names and "BSCALE" not in names
    got = torchfits.read(str(path), hdu=1)
    assert torch.allclose(got, raw.float() * 3.0, atol=0.01)


def _write_over_hdu_header(path, base, overlay):
    from torchfits import Header
    from torchfits.hdu import HDUList, TensorHDU

    hdu = TensorHDU(torch.zeros(2, 3), header=Header(base))
    torchfits.write(str(path), HDUList([hdu]), header=Header(overlay))
    return torchfits.read_header(str(path))


@pytest.mark.parametrize("key", ["object", "Object", "OBJECT  ", "HIERARCH OBJECT"])
def test_a_header_overlay_replaces_the_base_keyword_in_any_spelling(tmp_path, key):
    # An overlay "object" stayed beside the base's OBJECT, and the replay
    # (one card per upper-cased key) wrote the base's value.
    back = _write_over_hdu_header(
        tmp_path / "out.fits", [("OBJECT", "base", "")], [(key, "overlay", "")]
    )
    assert back["OBJECT"] == "overlay"
    assert [card.key for card in back.cards].count("OBJECT") == 1


def test_a_header_overlay_continue_card_keeps_the_base_ones(tmp_path):
    # Taken for a keyword the overlay sets, an overlay CONTINUE card
    # dropped the base's detached CONTINUE cards.
    back = _write_over_hdu_header(
        tmp_path / "out.fits",
        [("OBJECT", "x" * 100, ""), ("CONTINUE", "base", "")],
        [("CONTINUE", "overlay", "")],
    )
    assert back["OBJECT"] == "x" * 100
    assert [c.value for c in back.cards if c.key == "CONTINUE"] == ["base", "overlay"]


def _read_with_comments(tmp_path):
    from torchfits import Header

    src = str(tmp_path / "src.fits")
    cards = [("OBJECT", "M31", "target"), ("ESO DET DIT", 1.5, "integration time")]
    torchfits.write(src, torch.zeros(2, 2), header=Header(cards))
    return torchfits.read(src, return_header=True)


def _write_with_overlay(how, out, data, header, overlay):
    from torchfits.hdu import HDUList, TensorHDU

    if how == "dict":
        torchfits.write(out, {"data": data, "header": header}, header=overlay)
    elif how == "list":
        torchfits.write(out, [{"data": data, "header": header}], header=overlay)
    elif how == "hdulist":
        torchfits.write(out, HDUList([TensorHDU(data, header=header)]), header=overlay)
    else:
        hdus = HDUList([TensorHDU(data, header=header)])
        torchfits.write(out, hdus, header=overlay, compress="RICE_1")


@pytest.mark.parametrize("how", ["dict", "list", "hdulist", "hdulist-compressed"])
@pytest.mark.parametrize(
    ("key", "keyword", "value", "comment"),
    [
        ("HIERARCH ESO DET DIT", "ESO DET DIT", 7.0, "integration time"),
        ("OBJECT  ", "OBJECT", "M33", "target"),
        ("HIERARCH OBJECT", "OBJECT", "M33", "target"),
        ("object", "OBJECT", "M33", "target"),
    ],
)
def test_an_overlay_spelled_otherwise_takes_the_read_comment(
    tmp_path, how, key, keyword, value, comment
):
    # A header from read(..., return_header=True) holds each card comment as
    # a KEY_COMMENT entry. Where an overlay card in another spelling took
    # the place of KEY, the entry was written as a "HIERARCH KEY_COMMENT"
    # card of its own and the overlay card went without the comment.
    data, header = _read_with_comments(tmp_path)
    out = str(tmp_path / "out.fits")
    _write_with_overlay(how, out, data, header, {key: value})
    back = torchfits.read_header(out, hdu=1 if how == "hdulist-compressed" else 0)
    assert [card.key for card in back.cards if card.key.endswith("_COMMENT")] == []
    card = back.card(keyword)
    assert (card.value, card.comment) == (value, comment)


@pytest.mark.parametrize("key", ["BZERO", "bzero", "BZERO   ", "HIERARCH BZERO"])
@pytest.mark.parametrize(
    "options",
    [{}, {"compress": "RICE_1"}, {"compress": "GZIP_1", "int_to_float": True}],
    ids=["plain", "compressed", "int-to-float"],
)
def test_an_int8_blank_beside_a_stale_bzero_is_moved_once(tmp_path, key, options):
    # BLANK = 7 names the pixel 7, stored as the code 135 under BZERO = -128,
    # which marks the header as holding stored codes. Dropping the stale
    # BZERO = 0 in another spelling dropped that marker too, and the
    # compressed writers' second pass moved BLANK again: it raised.
    image = torch.tensor([[-128, -1, 0, 7]], dtype=torch.int8)
    out = str(tmp_path / "out.fits")
    torchfits.write(out, image, header={"BLANK": 7, key: 0}, **options)
    got = torchfits.read(out, hdu=1 if options else 0)
    assert got[0, :3].tolist() == [-128, -1, 0]
    assert torch.isnan(got[0, 3])


@pytest.mark.parametrize("key", ["TZERO1", "tzero1", "TZERO1  ", "HIERARCH TZERO1"])
def test_a_caller_tzero_in_any_key_spelling_is_the_column_offset(tmp_path, key):
    # Only an exact "TZERO1" key was taken as the caller's offset: in another
    # spelling the uint16 column kept the convention (TZERO = 32768, 'I')
    # instead of the int32 storage TZERO = 0 asks for.
    out = str(tmp_path / "t.fits")
    column = np.array([0, 1, 40000, 65535], dtype=np.uint16)
    torchfits.table.write(out, {"a": column}, header={key: 0})
    header = torchfits.read_header(out, hdu=1)
    assert (header["TFORM1"], header["TZERO1"]) == ("J", 0)
    assert np.asarray(torchfits.table.read(out)["a"]).tolist() == column.tolist()


@pytest.mark.parametrize("key", ["EXTNAME", "extname", "EXTNAME  ", "HIERARCH EXTNAME"])
@pytest.mark.parametrize("how", ["write", "writer"])
def test_extname_replaces_the_header_extname_in_any_spelling(tmp_path, key, how):
    # extname= set the exact EXTNAME key: a lowercase "extname" card stayed
    # beside it and its value was the one written.
    out = str(tmp_path / "t.fits")
    data = {"a": np.arange(3)}
    if how == "write":
        torchfits.table.write(out, data, header={key: "A"}, extname="B")
    else:
        with torchfits.table.writer(out, header={key: "A"}, extname="B") as writer:
            writer.write(data)
    assert torchfits.read_header(out, hdu=1)["EXTNAME"] == "B"


@pytest.mark.parametrize("how", ["dict", "list", "hdulist", "hdulist-compressed"])
@pytest.mark.parametrize("key", ["OBJECT", "OBJECT  ", "HIERARCH OBJECT", "object"])
def test_an_overlay_card_with_its_own_comment_drops_the_read_entry(tmp_path, how, key):
    # The overlay card keeps its own comment, and the read header's
    # OBJECT_COMMENT entry, the comment of the card it replaces, goes with
    # that card instead of being written as a card of its own.
    from torchfits import Header

    data, header = _read_with_comments(tmp_path)
    out = str(tmp_path / "out.fits")
    _write_with_overlay(how, out, data, header, Header([(key, "M33", "new")]))
    back = torchfits.read_header(out, hdu=1 if how == "hdulist-compressed" else 0)
    assert [card.key for card in back.cards if card.key.endswith("_COMMENT")] == []
    card = back.card("OBJECT")
    assert (card.value, card.comment) == ("M33", "new")


@pytest.mark.parametrize(
    ("dtype", "key"),
    [
        (torch.uint16, "bſcale"),
        (torch.uint16, "bzero\xa0"),
        (torch.uint16, "\xa0bzero"),
        (torch.uint16, "bzero\x1c"),
        (torch.uint32, "bzero\xa0"),
        (torch.int8, "bſcale"),
        (torch.int8, "bzero\xa0"),
        (torch.int8, "\xa0bzero"),
        (torch.int8, "bzero\x1c"),
        (torch.float32, "blank\xa0"),
    ],
)
@pytest.mark.parametrize("how", ["write", "hdulist", "compressed"])
def test_a_scale_key_that_is_not_printable_ascii_is_refused(tmp_path, dtype, key, how):
    # str.strip and str.upper read "bſcale" as BSCALE and strip a no-break
    # space or a control character: an unsigned or int8 image dropped such a
    # key as a stale scale card, and a float image as BLANK, where every
    # other write refuses it.
    from torchfits.hdu import HDUList, TensorHDU

    out = str(tmp_path / "out.fits")
    image = torch.zeros(2, 3, dtype=dtype)
    with pytest.raises(ValueError, match="printable ASCII"):
        if how == "hdulist":
            torchfits.write(out, HDUList([TensorHDU(image, header={key: 2})]))
        else:
            torchfits.write(out, image, header={key: 2}, compress=how == "compressed")


@pytest.mark.parametrize("key", ["HISTORY\t", "COMMENT\xa0", "CONTINUE\t"])
@pytest.mark.parametrize("how", ["image", "table"])
def test_a_commentary_name_with_a_bad_byte_is_refused_for_that_byte(tmp_path, key, how):
    # str.strip took "HISTORY\t" for a HISTORY key, and the write refused
    # it as a card that must not be HISTORY or COMMENT.
    out = str(tmp_path / "out.fits")
    with pytest.raises(ValueError, match="printable ASCII"):
        if how == "image":
            torchfits.write(out, torch.zeros(2), header={key: "x"})
        else:
            torchfits.table.write(out, {"a": np.arange(2)}, header={key: "x"})
