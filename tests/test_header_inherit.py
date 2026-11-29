"""FN-7: the FITS INHERIT convention (read_header / open / CLI ``--inherit``)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import torchfits


def _card(key: str, value: object = None, comment: str = "") -> str:
    if key in ("COMMENT", "HISTORY"):
        return f"{key:8}{value}".ljust(80)
    if isinstance(value, bool):
        text = ("T" if value else "F").rjust(20)
    elif isinstance(value, str):
        text = ("'" + value.ljust(8) + "'").ljust(20)
    else:
        text = str(value).rjust(20)
    card = f"{key:8}= {text}"
    if comment:
        card += f" / {comment}"
    return card.ljust(80)


def _hdu(cards: list[str], data: bytes = b"") -> bytes:
    header = ("".join(cards) + "END".ljust(80)).encode("ascii")
    header += b" " * (-len(header) % 2880)
    return header + data + b"\0" * (-len(data) % 2880)


def _image_ext(extname: str, *extra: str) -> bytes:
    data = np.arange(6, dtype=">i2").tobytes()
    cards = [
        _card("XTENSION", "IMAGE"),
        _card("BITPIX", 16),
        _card("NAXIS", 2),
        _card("NAXIS1", 3),
        _card("NAXIS2", 2),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        *extra,
        _card("EXTNAME", extname),
    ]
    return _hdu(cards, data)


@pytest.fixture
def inherit_file(tmp_path):
    primary = _hdu(
        [
            _card("SIMPLE", True),
            _card("BITPIX", 8),
            _card("NAXIS", 0),
            _card("EXTEND", True),
            _card("TELESCOP", "HST", "telescope"),
            _card("OBSERVER", "PRIMARY"),
            _card("EXPTIME", 12.5),
            _card("BSCALE", 2),
            _card("CHECKSUM", "AAAAAAAAAAAAAAAA"),
            _card("DATASUM", "0"),
            _card("COMMENT", "primary comment"),
            _card("HISTORY", "primary history"),
        ]
    )
    blob = primary
    blob += _image_ext(
        "SCI", _card("INHERIT", True, "inherit primary"), _card("OBSERVER", "EXT")
    )
    blob += _image_ext("ERR", _card("INHERIT", False))
    blob += _image_ext("DQ")
    path = tmp_path / "inherit.fits"
    path.write_bytes(blob)
    return str(path)


def test_read_header_default_does_not_inherit(inherit_file):
    header = torchfits.read_header(inherit_file, "SCI")
    assert "TELESCOP" not in header
    assert header["INHERIT"] is True


def test_read_header_inherit_merges_primary(inherit_file):
    header = torchfits.read_header(inherit_file, "SCI", inherit=True)
    assert header["TELESCOP"] == "HST"
    assert header["EXPTIME"] == 12.5
    assert header["OBSERVER"] == "EXT"  # the extension wins
    # Structural, integrity, scaling and commentary cards stay behind.
    for key in ("SIMPLE", "EXTEND", "BSCALE", "CHECKSUM", "DATASUM"):
        assert key not in header
    assert header["NAXIS"] == 2 and header["BITPIX"] == 16
    assert header.get_comment() == [] and header.get_history() == []
    # Merged once: INHERIT reads F, as the convention asks.
    assert header["INHERIT"] is False
    keys = [card.key for card in header.cards]
    assert keys.index("EXTNAME") < keys.index("TELESCOP")
    assert [c.comment for c in header.cards if c.key == "TELESCOP"] == ["telescope"]


@pytest.mark.parametrize("hdu", ["ERR", "DQ", 0])
def test_inherit_needs_inherit_t_in_an_extension(inherit_file, hdu):
    plain = torchfits.read_header(inherit_file, hdu)
    merged = torchfits.read_header(inherit_file, hdu, inherit=True)
    assert list(merged.cards) == list(plain.cards)


def test_open_inherit(inherit_file):
    with torchfits.open(inherit_file, inherit=True) as hdul:
        assert hdul["SCI"].header["TELESCOP"] == "HST"
        assert "TELESCOP" not in hdul["ERR"].header
        assert hdul["SCI"].to_tensor().tolist() == [[0, 1, 2], [3, 4, 5]]
    with torchfits.open(inherit_file) as hdul:
        assert "TELESCOP" not in hdul["SCI"].header


def test_cli_header_inherit(inherit_file):
    def run(*extra: str) -> list[dict]:
        out = subprocess.run(
            [sys.executable, "-m", "torchfits.cli", "header", "--json", "-e", "1"]
            + list(extra)
            + [inherit_file],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return json.loads(out)

    assert "TELESCOP" not in {r["keyword"] for r in run()}
    assert "TELESCOP" in {r["keyword"] for r in run("--inherit")}
