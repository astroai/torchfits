"""``read_header(decompress=True)``: a tile-compressed image's own header.

The stored header of a tile-compressed HDU describes its ``BINTABLE`` of
tiles (``NAXIS1`` is the tile-table row width), so anything that sized the
image from it (a WCS, a cutout planner) got the table's axes while
``read()`` returned the image. ``decompress=True`` gives the header funpack
restores; the default still returns the stored header.
"""

from __future__ import annotations

import pytest
import torch

import torchfits
from torchfits._hdu.header import decompressed_image_header

USER = {
    "OBJECT": "M31",
    "CTYPE1": "RA---TAN",
    "CTYPE2": "DEC--TAN",
    "CRPIX1": 35.5,
    "CRPIX2": 45.5,
    "CRVAL1": 10.68,
    "CRVAL2": 41.27,
    "CD1_1": -5.0e-5,
    "CD2_2": 5.0e-5,
}


def _write(path, data, *, compress, header=None):
    torchfits.write(
        str(path),
        data,
        header={**USER, **(header or {})},
        compress=compress,
        overwrite=True,
    )
    return str(path)


@pytest.mark.parametrize(
    ("dtype", "bitpix"), [(torch.float32, -32), (torch.int16, 16), (torch.int32, 32)]
)
def test_compressed_image_reads_its_own_header(tmp_path, dtype, bitpix):
    data = (torch.arange(90 * 70) % 1000).to(dtype).reshape(90, 70)
    packed = _write(tmp_path / "c.fits", data, compress="RICE_1")
    plain = _write(tmp_path / "p.fits", data, compress=False)

    stored = torchfits.read_header(packed, 1)
    assert stored["XTENSION"] == "BINTABLE" and stored["ZIMAGE"] is True

    header = torchfits.read_header(packed, 1, decompress=True)
    assert header["XTENSION"] == "IMAGE"
    assert header["BITPIX"] == bitpix
    assert (header["NAXIS"], header["NAXIS1"], header["NAXIS2"]) == (2, 70, 90)
    assert (header["PCOUNT"], header["GCOUNT"]) == (0, 1)
    assert tuple(header[f"NAXIS{i}"] for i in (2, 1)) == tuple(
        torchfits.read(packed, 1).shape
    )
    leaked = [
        k
        for k in header
        if k in ("ZIMAGE", "ZCMPTYPE", "ZBITPIX", "ZNAXIS", "TFIELDS", "THEAP")
        or k.startswith(("ZTILE", "ZNAME", "ZVAL", "TTYPE", "TFORM", "ZNAXIS"))
    ]
    assert leaked == []
    assert header.get("EXTNAME") is None  # the default COMPRESSED_IMAGE name
    # Same image cards as the uncompressed write of the same data.
    reference = torchfits.read_header(plain, 0)
    for key in (*USER, "BITPIX", "NAXIS", "NAXIS1", "NAXIS2"):
        assert header[key] == reference[key], key
    # The first cards are the mandatory image keywords, in order.
    assert [c.key for c in header.cards[:6]] == [
        "XTENSION",
        "BITPIX",
        "NAXIS",
        "NAXIS1",
        "NAXIS2",
        "PCOUNT",
    ]


def test_user_extname_and_checksums_are_kept(tmp_path):
    stored = torchfits.Header(
        [
            ("XTENSION", "BINTABLE", ""),
            ("BITPIX", 8, ""),
            ("NAXIS", 2, ""),
            ("NAXIS1", 8, ""),
            ("NAXIS2", 3, ""),
            ("PCOUNT", 100, ""),
            ("GCOUNT", 1, ""),
            ("TFIELDS", 1, ""),
            ("TTYPE1", "COMPRESSED_DATA", ""),
            ("TFORM1", "1PB(40)", ""),
            ("ZIMAGE", True, ""),
            ("ZTENSION", "IMAGE", ""),
            ("ZBITPIX", 16, ""),
            ("ZNAXIS", 1, ""),
            ("ZNAXIS1", 300, ""),
            ("ZTILE1", 100, ""),
            ("ZCMPTYPE", "RICE_1", ""),
            ("ZNAME1", "BLOCKSIZE", ""),
            ("ZVAL1", 32, ""),
            ("EXTNAME", "SCI", ""),
            ("BLANK", -32768, ""),
            ("CHECKSUM", "table-sum", ""),
            ("DATASUM", "1", ""),
            ("ZHECKSUM", "image-sum", "HDU checksum"),
            ("ZDATASUM", "42", "data unit checksum"),
            ("HISTORY", "kept", ""),
        ]
    )
    header = decompressed_image_header(stored)
    assert header["EXTNAME"] == "SCI"
    assert header["BLANK"] == -32768
    assert (header["CHECKSUM"], header["DATASUM"]) == ("image-sum", "42")
    assert header.get_history() == ["kept"]
    assert (header["BITPIX"], header["NAXIS"], header["NAXIS1"]) == (16, 1, 300)
    assert "ZHECKSUM" not in header and "ZVAL1" not in header


def test_other_hdus_are_unaffected(tmp_path):
    data = torch.zeros((4, 5), dtype=torch.float32)
    plain = _write(tmp_path / "p.fits", data, compress=False)
    packed = _write(tmp_path / "c.fits", data, compress="GZIP_1")
    assert dict(torchfits.read_header(plain, 0, decompress=True)) == dict(
        torchfits.read_header(plain, 0)
    )
    # The empty primary in front of a compressed image.
    assert dict(torchfits.read_header(packed, 0, decompress=True)) == dict(
        torchfits.read_header(packed, 0)
    )


def test_incomplete_compression_cards_fail_closed():
    with pytest.raises(ValueError, match="ZNAXIS"):
        decompressed_image_header(
            torchfits.Header(
                [("ZIMAGE", True, ""), ("ZBITPIX", -32, ""), ("ZNAXIS", 2, "")]
            )
        )


def test_decompress_and_inherit_compose(tmp_path):
    data = torch.ones((6, 8), dtype=torch.float32)
    path = str(tmp_path / "c.fits")
    torchfits.write(
        path, data, header={"INHERIT": True}, compress="RICE_1", overwrite=True
    )
    header = torchfits.read_header(path, 1, inherit=True, decompress=True)
    assert header["XTENSION"] == "IMAGE" and header["NAXIS1"] == 8
