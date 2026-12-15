"""Header cards are picked by the keyword the native writers write them as.

The writers strip a key, upper-case it and drop a leading ``HIERARCH``
token, so ``"bzero"``, ``"BZERO   "`` and ``"HIERARCH BZERO"`` all write the
``BZERO`` card. The write boundary dropped the cards it owns under the bare
spelling only: a ``"HIERARCH ZNAXIS1"`` card reshaped a compressed image,
``"HIERARCH ZCMPTYPE"`` left the file unreadable, ``"HIERARCH TSCAL1"``
rescaled a column, and a stale BZERO or BSCALE so spelled shifted or scaled
every pixel.
"""

import warnings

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


@pytest.mark.parametrize("key", ["TUNIT9\n", "TDIM9\n", "TNULL9\n"])
@pytest.mark.parametrize("how", ["write", "writer", "hdulist"])
def test_a_column_card_key_with_a_line_break_is_refused(tmp_path, key, how):
    # "$" also matches before a trailing newline: "TUNIT9\n" was taken for
    # the card of column 9, which a 1-column table does not have, and
    # dropped, where the writers refuse the key.
    from torchfits.hdu import HDUList, TableHDU

    out = str(tmp_path / "t.fits")
    data = {"a": np.arange(3, dtype=np.int16)}
    with pytest.raises(ValueError, match="printable ASCII"):
        if how == "write":
            torchfits.table.write(out, data, header={key: "1"})
        elif how == "writer":
            with torchfits.table.writer(out, header={key: "1"}) as writer:
                writer.write(data)
        else:
            torchfits.write(out, HDUList([TableHDU(data, header={key: "1"})]))


def _selected_table_header(tmp_path, key, value="km"):
    from torchfits.hdu import TableHDURef

    src = str(tmp_path / "src.fits")
    data = {"a": np.arange(3, dtype=np.int16), "b": np.arange(3.0)}
    torchfits.table.write(src, data)
    with torchfits.open(src) as hdul:
        hdu = hdul[1]
        table = hdu.materialize() if isinstance(hdu, TableHDURef) else hdu
    table.header[key] = value
    out = str(tmp_path / "out.fits")
    table.select(["b"]).to_fits(out)
    return torchfits.read_header(out, hdu=1)


@pytest.mark.parametrize("key", [" TUNIT2", "TUNIT2 ", "HIERARCH TUNIT2", "tunit2"])
def test_a_selected_table_moves_a_column_card_in_any_spelling(tmp_path, key):
    # Column 2 is column 1 once selected: its unit moves with it. Only the
    # upper-cased spelling did; a padded or HIERARCH one was dropped as a card
    # of a column no longer there (1.4.0 left it on column 2).
    header = _selected_table_header(tmp_path, key)
    assert header["TTYPE1"] == "b"
    assert header.get("TUNIT1") == "km"
    assert "TUNIT2" not in header


def test_a_selected_table_refuses_a_column_card_key_that_is_not_ascii(tmp_path):
    # "tunıt2".upper() is "TUNIT2": the dotless i made it column 2's unit,
    # renamed TUNIT1, where every write refuses the key.
    with pytest.raises(ValueError, match="printable ASCII"):
        _selected_table_header(tmp_path, "tunıt2")


def _write_groups(path, key, value):
    from torchfits import Header
    from torchfits._hdu.groups import RandomGroups

    groups = RandomGroups(
        data=torch.arange(12, dtype=torch.float32).reshape(3, 2, 2),
        par_array=torch.zeros(3, 1),
        parnames=("U",),
        header=Header([(key, value, "")]),
    )
    torchfits.write(path, groups)


@pytest.mark.parametrize(
    ("key", "value"),
    [(" BSCALE", 2.0), ("BSCALE ", 2.0), ("HIERARCH BZERO", 5.0), (" PTYPE1", "V")],
)
def test_random_groups_drop_a_derived_card_in_any_spelling(tmp_path, key, value):
    # The groups writer derives these cards; it dropped a user card of the
    # same keyword under the upper-cased spelling only, so " BSCALE" was
    # written next to unscaled values (they read back doubled) and " PTYPE1"
    # as a second PTYPE1 card.
    out = str(tmp_path / "g.fits")
    _write_groups(out, key, value)
    back = torchfits.read(out)
    assert back.data.reshape(-1).tolist() == list(range(12))
    header = torchfits.read_header(out)
    assert "BSCALE" not in header and "BZERO" not in header
    assert [card.value for card in header.cards if card.key == "PTYPE1"] == ["U"]


@pytest.mark.parametrize("key", ["bſcale", "BZERO\n"])
def test_random_groups_refuse_a_scale_key_that_is_not_printable_ascii(tmp_path, key):
    # "bſcale".upper() is "BSCALE", and "$" matches before a trailing
    # newline: both were dropped as derived cards instead of refused.
    with pytest.raises(ValueError, match="printable ASCII"):
        _write_groups(str(tmp_path / "g.fits"), key, 2.0)


@pytest.mark.parametrize(
    "key",
    ["HIERARCH TTYPE1000", "HIERARCH TFORM12345", "HIERARCH ZTILE1000"],
)
@pytest.mark.parametrize("how", ["image", "table"])
def test_a_long_hierarch_key_ending_in_digits_is_kept(tmp_path, key, how):
    # A card the writers derive is an 8-character keyword with an index of
    # 1 to 3 digits; a longer name is written as a HIERARCH card of its own.
    # The write boundary took "HIERARCH TTYPE1000" for a TTYPE card and
    # dropped it, where 1.4.0 wrote it.
    out = str(tmp_path / "out.fits")
    if how == "image":
        torchfits.write(out, torch.zeros(2, 2), header={key: 7})
    else:
        data = {"a": np.arange(3, dtype=np.int16)}
        torchfits.table.write(out, data, header={key: 7})
    header = torchfits.read_header(out, hdu=0 if how == "image" else 1)
    assert header[key.removeprefix("HIERARCH ")] == 7


@pytest.mark.parametrize(
    "key", ["HIERARCH TUNIT1000", "HIERARCH TUNIT123456", "HIERARCH TCTYP999A"]
)
@pytest.mark.parametrize("how", ["write", "select"])
def test_a_long_hierarch_column_key_is_not_a_column_card(tmp_path, key, how):
    # No column has the index 1000 (TFIELDS <= 999), and "TCTYP999A" has 9
    # characters: each is a HIERARCH card of its own. table.write dropped it
    # as an annotation past the last column, and a select as the card of a
    # column not kept.
    if how == "write":
        out = str(tmp_path / "out.fits")
        data = {"a": np.arange(3, dtype=np.int16), "b": np.arange(3.0)}
        torchfits.table.write(out, data, header={key: "km"})
        header = torchfits.read_header(out, hdu=1)
    else:
        header = _selected_table_header(tmp_path, key)
    assert header[key.removeprefix("HIERARCH ")] == "km"


@pytest.mark.parametrize(
    "key",
    [
        "HIERARCH QQQQQ1000",
        "HIERARCH TTYPE1000",
        "HIERARCH TFORM1000",
        "HIERARCH TBCOL1000",
    ],
)
def test_a_long_hierarch_column_key_goes_with_the_other_header_cards(tmp_path, key):
    # A HIERARCH card goes in the file before the TSCALn/TZEROn cards the
    # table writer derives for a uint16 column. The native table writer
    # took "TTYPE1000", "TFORM1000" and "TBCOL1000" (9 characters, no
    # column's keyword) for column 1000's cards, skipped them with the
    # cards it had written, and the replay wrote them after TZERO1 (1.4.0
    # did the same).
    out = str(tmp_path / "out.fits")
    data = {"u": np.array([0, 40000], dtype=np.uint16), "f": np.arange(2.0)}
    torchfits.table.write(out, data, header={key: "FOO"})
    keys = list(torchfits.read_header(out, hdu=1).keys())
    name = key.removeprefix("HIERARCH ")
    assert keys.index(name) < keys.index("TSCAL1") < keys.index("TZERO1")


@pytest.mark.parametrize(
    "key", ["HIERARCH PTYPE12345678", "HIERARCH PSCAL1000", "HIERARCH PZERO1000"]
)
def test_random_groups_keep_a_long_hierarch_key_ending_in_digits(tmp_path, key):
    # The groups writer derives PTYPEn, PSCALn and PZEROn for an n of 1 to 3
    # digits. It dropped these longer names too, where the other writers
    # and 1.4.0 write them as HIERARCH cards.
    out = str(tmp_path / "g.fits")
    _write_groups(out, key, 7)
    assert torchfits.read(out).data.reshape(-1).tolist() == list(range(12))
    assert torchfits.read_header(out)[key.removeprefix("HIERARCH ")] == 7


def test_an_ascii_table_keeps_a_tdim_key_no_column_has(tmp_path):
    # "HIERARCH TDIM1000" writes TDIM1000, the TDIM of no column: it was
    # dropped with a warning, as a cell shape an ASCII table cannot carry.
    out = str(tmp_path / "out.fits")
    data = {"a": np.arange(3, dtype=np.int32)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torchfits.table.write(
            out, data, header={"HIERARCH TDIM1000": "(1)"}, table_type="ascii"
        )
    assert not [w for w in caught if "TDIM" in str(w.message)]
    assert torchfits.read_header(out, hdu=1)["TDIM1000"] == "(1)"


@pytest.mark.parametrize("how", ["table", "select", "groups", "ascii"])
def test_an_indexed_key_with_a_digit_that_is_not_ascii_is_refused(tmp_path, how):
    # \d and str.isdigit take any decimal digit: "TNULL٣" was dropped
    # as the null of a third column, a select renamed "TUNIT٢" TUNIT1,
    # and "PTYPE١" and an ASCII table's "TDIM١" were dropped, where
    # the writers refuse the key.
    out = str(tmp_path / "out.fits")
    with pytest.raises(ValueError, match="printable ASCII"):
        if how == "table":
            data = {"a": np.arange(3, dtype=np.int16), "b": np.arange(3.0)}
            torchfits.table.write(out, data, header={"TNULL٣": 5})
        elif how == "select":
            _selected_table_header(tmp_path, "TUNIT٢")
        elif how == "groups":
            _write_groups(out, "PTYPE١", "V")
        else:
            data = {"a": np.arange(3, dtype=np.int32)}
            torchfits.table.write(
                out, data, header={"TDIM١": "(1)"}, table_type="ascii"
            )


@pytest.mark.parametrize(
    ("key", "value", "params"),
    [
        ("PSCAL1", 0.5, [0.5, 1.5, 2.5]),
        ("pscal1", 0.5, [0.5, 1.5, 2.5]),
        ("PSCAL1 ", 0.5, [0.5, 1.5, 2.5]),
        ("HIERARCH PSCAL1", 0.5, [0.5, 1.5, 2.5]),
        ("pzero1", 32768.0, [40000.0, 40001.0, 40002.0]),
        (" PZERO1", 32768.0, [40000.0, 40001.0, 40002.0]),
    ],
)
def test_random_groups_apply_a_parameter_scale_in_any_spelling(
    tmp_path, key, value, params
):
    # Integer groups store a parameter as (value - PZEROn) / PSCALn. The
    # writer read PSCALn and PZEROn under that spelling alone and dropped any
    # other as a derived card, unapplied: [0.5, 1.5, 2.5] read back
    # [0, 2, 2], and 40000 did not fit int16. 1.4.0 wrote the card unapplied.
    from torchfits import Header
    from torchfits._hdu.groups import RandomGroups

    out = str(tmp_path / "g.fits")
    groups = RandomGroups(
        data=torch.arange(12, dtype=torch.int16).reshape(3, 2, 2),
        par_array=torch.tensor(params, dtype=torch.float64).reshape(3, 1),
        parnames=("U",),
        header=Header([(key, value, "")]),
    )
    torchfits.write(out, groups)
    back = torchfits.read(out)
    assert back.par_array.reshape(-1).tolist() == params
    assert back.data.reshape(-1).tolist() == list(range(12))
    header = torchfits.read_header(out)
    assert header[key.removeprefix("HIERARCH ").strip().upper()] == value


@pytest.mark.parametrize("key", ["BZERO", "bzero", " BZERO", "HIERARCH BZERO"])
@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32])
def test_an_unsigned_image_writes_its_bzero_in_place_of_any_spelling(
    tmp_path, key, dtype
):
    # The unsigned convention's BZERO takes the place of the header's BZERO
    # card, whatever its spelling: a spelling other than the plain one was
    # dropped and BZERO appended after BSCALE, so the file depended on how
    # the key was spelled (1.4.0 put BZERO in place for every spelling).
    out = str(tmp_path / "u.fits")
    image = torch.arange(6, dtype=torch.int64).reshape(2, 3).to(dtype)
    torchfits.write(out, image, header={"OBJECT": "M31", key: 5.0, "DATE-OBS": "x"})
    keys = [
        card.key
        for card in torchfits.read_header(out).cards
        if card.key in ("OBJECT", "BZERO", "DATE-OBS", "BSCALE")
    ]
    assert keys == ["OBJECT", "BZERO", "DATE-OBS", "BSCALE"]
    assert torch.equal(torchfits.read(out), image)


@pytest.mark.parametrize("how", ["image", "table"])
@pytest.mark.parametrize("key", ["OBJECT", "EXTNAME"])
def test_the_later_spelling_of_a_repeated_keyword_wins(tmp_path, how, key):
    # The writer writes the card of each spelling in turn and updates the
    # keyword in place, so of "OBJECT" then "object" the later value is the
    # one in the file, as of "OBJECT" then "OBJECT ". The lowercase spelling
    # lost to the earlier card (one card was kept per upper-cased key);
    # 1.4.0 wrote the later value.
    out = str(tmp_path / "o.fits")
    header = torchfits.Header([(key, "A", ""), (key.lower(), "B", "")])
    if how == "image":
        torchfits.write(out, torch.zeros(2, 2), header=header)
    else:
        torchfits.table.write(out, {"a": np.arange(3)}, header=header)
    assert torchfits.read_header(out, hdu=0 if how == "image" else 1)[key] == "B"


@pytest.mark.parametrize("key", ["EXTNAME", "extname", " EXTNAME"])
def test_a_selected_table_writes_an_extname_set_in_any_spelling(tmp_path, key):
    # The table read back has EXTNAME = 'Table'; an EXTNAME set over it in
    # any spelling is the one written. "extname" lost to the earlier card.
    header = _selected_table_header(tmp_path, key, "SCI")
    assert header["EXTNAME"] == "SCI"


@pytest.mark.parametrize("key", ["TDIM3", "tdim3", " TDIM3", "HIERARCH TDIM3"])
def test_a_table_hdu_keeps_column_cards_given_by_position(tmp_path, key):
    # A hand-built header that annotates the written columns by position
    # (TDIM3 and TUNIT3, no TTYPE3) is written as table.write writes it.
    # TableHDU.to_fits renumbered it by name, and column 3, named "COL3"
    # from its TDIM3 card, is not written: the plain and lowercase spellings
    # lost both cards (as in 1.4.0), the padded and HIERARCH ones kept them.
    from torchfits.hdu import TableHDU

    data = {
        "a": np.arange(3, dtype=np.int16),
        "b": np.arange(3.0),
        "c": np.arange(6, dtype=np.int32).reshape(3, 2),
    }
    header = torchfits.Header([(key, "(2)", ""), ("TUNIT3", "km", "")])
    out = str(tmp_path / "t.fits")
    TableHDU(dict(data), header=header).to_fits(out)
    written = torchfits.read_header(out, hdu=1)
    assert (written.get("TDIM3"), written.get("TUNIT3")) == ("(2)", "km")
    assert torchfits.read(out, hdu=1)["c"].tolist() == data["c"].tolist()


@pytest.mark.parametrize("key", ["TFIELDS", "tfields", "TFIELDS ", "HIERARCH TFIELDS"])
def test_a_table_hdu_counts_its_columns_from_a_tfields_in_any_spelling(tmp_path, key):
    # TableHDU.to_fits renumbers a header's column cards by the names of its
    # columns, and TTYPE3 names column 3 past TFIELDS = 2 too (a header
    # keeps the TFIELDS of the file it was read from when a column is
    # added): TUNIT3 is c's, in any spelling of TFIELDS. The plain one was
    # taken to count the columns, so TTYPE3 named none and TUNIT3 was
    # dropped (1.4.0 did the same); a "tfields", padded or HIERARCH one was
    # read as absent and the TTYPEn cards were counted instead.
    from torchfits.hdu import TableHDU

    data = {
        "a": np.arange(3, dtype=np.int16),
        "b": np.arange(3.0),
        "c": np.arange(3, dtype=np.int32),
    }
    header = torchfits.Header(
        [(key, 2, "")]
        + [(f"TTYPE{i}", name, "") for i, name in enumerate("abc", start=1)]
        + [("TUNIT3", "m", "")]
    )
    out = str(tmp_path / "t.fits")
    TableHDU(dict(data), header=header).to_fits(out)
    written = torchfits.read_header(out, hdu=1)
    assert (written["TFIELDS"], written.get("TUNIT3")) == (3, "m")
    assert torchfits.read(out, hdu=1)["c"].tolist() == data["c"].tolist()


@pytest.mark.parametrize("key", ["TTYPE1", "ttype1", " TTYPE1", "HIERARCH TTYPE1"])
def test_a_table_hdu_names_its_columns_from_a_ttype_in_any_spelling(tmp_path, key):
    # TableHDU.to_fits names the header's columns from its TTYPEn cards to
    # renumber their cards. A padded or HIERARCH TTYPE1 was not found (the
    # lookup folded the letter case only), so column 1 was "COL1", a column
    # not written, and its TUNIT1 and TNULL1 were dropped (1.4.0 did the
    # same).
    from torchfits.hdu import TableHDU

    data = {"a": np.arange(3, dtype=np.int16), "b": np.arange(3.0)}
    header = torchfits.Header(
        [
            ("TFIELDS", 2, ""),
            (key, "a", ""),
            ("TFORM1", "1I", ""),
            ("TUNIT1", "km", ""),
            ("TNULL1", -9, ""),
            ("TTYPE2", "b", ""),
            ("TFORM2", "1D", ""),
        ]
    )
    out = str(tmp_path / "t.fits")
    TableHDU(dict(data), header=header).to_fits(out)
    written = torchfits.read_header(out, hdu=1)
    assert (written.get("TUNIT1"), written.get("TNULL1")) == ("km", -9)


@pytest.mark.parametrize("key", ["TTYPE1", "ttype1", " TTYPE1", "HIERARCH TTYPE1"])
@pytest.mark.parametrize("how", ["hdulist", "replace"])
def test_a_table_hdu_drops_the_cards_of_a_column_its_header_names_otherwise(
    tmp_path, how, key
):
    # A TableHDU whose header names column 1 "FOO" holds another column
    # there: the header's TUNIT1 and TNULL1 describe FOO and are dropped.
    # TUNIT2, set by index for a column the header does not name, stays on
    # the second column, b. The rewrite read TTYPE1 in its plain spelling
    # only, so any other spelling kept TUNIT1 and TNULL1 on column "a"
    # (1.4.0 also renamed column "a" to FOO on disk for a padded or
    # HIERARCH spelling).
    from torchfits.hdu import HDUList, TableHDU, TensorHDU

    data = {"a": np.arange(3, dtype=np.int16), "b": np.arange(3.0)}
    header = torchfits.Header(
        [
            (key, "FOO", ""),
            ("TFORM1", "1J", ""),
            ("TUNIT1", "km", ""),
            ("TNULL1", -9, ""),
            ("TUNIT2", "s", ""),
        ]
    )
    out = str(tmp_path / "t.fits")
    if how == "hdulist":
        HDUList([TensorHDU(), TableHDU(dict(data), header=header)]).write(out)
    else:
        torchfits.table.write(out, dict(data))
        torchfits.replace_hdu(out, 1, TableHDU(dict(data), header=header))
    written = torchfits.read_header(out, hdu=1)
    assert written["TTYPE1"] == "a"
    assert not {"TUNIT1", "TNULL1"} & set(written)
    assert written.get("TUNIT2") == "s"


@pytest.mark.parametrize("key", ["tunit1", " TUNIT1", "TUNIT1 ", "HIERARCH TUNIT1"])
@pytest.mark.parametrize("how", ["to_fits", "select"])
def test_a_table_hdu_writes_the_later_spelling_of_a_column_card(tmp_path, how, key):
    # Of a keyword given twice in two spellings ("TUNIT1" then "tunit1") the
    # writers keep the later value, as table.write does. TableHDU.to_fits
    # renumbers the column cards under their written names first, and of two
    # cards so named the earlier one was written.
    from torchfits.hdu import TableHDU

    data = {"a": np.arange(3, dtype=np.int16), "b": np.arange(3.0)}
    header = torchfits.Header(
        [
            ("TTYPE1", "a", ""),
            ("TUNIT1", "km", ""),
            ("OBJECT", "M31", ""),
            (key, "m", ""),
        ]
    )
    out = str(tmp_path / "t.fits")
    table = TableHDU(dict(data), header=header)
    (table if how == "to_fits" else table.select(["a"])).to_fits(out)
    assert torchfits.read_header(out, hdu=1)["TUNIT1"] == "m"
    ref = str(tmp_path / "ref.fits")
    torchfits.table.write(ref, dict(data), header=header)
    assert torchfits.read_header(ref, hdu=1)["TUNIT1"] == "m"
