"""Concise reprs for HDUList, HDUs, tables and headers.

``repr(hdul)`` is the ``hdul.info()`` table; each HDU's repr names its kind,
geometry and dtype; a tile-compressed image shows the image's shape and
dtype (not the BINTABLE of tiles) and its codec; a header prints as FITS
cards (the ``torchfits header`` layout), truncated in ``repr`` and complete
in ``str``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits


@pytest.fixture()
def mef(tmp_path):
    path = str(tmp_path / "mef.fits")
    torchfits.write(path, torch.zeros(4, 4))
    torchfits.insert_hdu(
        path, {"X": np.arange(3), "Y": np.arange(3.0)}, 1, header={"EXTNAME": "CAT"}
    )
    torchfits.insert_hdu(
        path,
        torch.arange(300.0).reshape(10, 30),
        2,
        header={"EXTNAME": "SCI"},
        compress="RICE_1",
    )
    return path


def test_hdulist_repr_matches_info(mef, capsys):
    with torchfits.open(mef) as hdul:
        hdul.info()
        assert repr(hdul) == capsys.readouterr().out.rstrip("\n")
        lines = repr(hdul).splitlines()
    assert lines[0] == f"Filename: {mef}"
    assert "CAT" in lines[3] and "(3R x 2C)" in lines[3]
    # The compressed image: its own geometry and dtype, plus the codec.
    assert "SCI" in lines[4] and "(10, 30)" in lines[4]
    assert "float32 (RICE_1)" in lines[4]


def test_hdu_reprs(mef):
    with torchfits.open(mef) as hdul:
        assert repr(hdul[0]) == "TensorHDU(name='PRIMARY', shape=(4, 4), dtype=float32)"
        assert repr(hdul[1]) == "TableHDURef(name='CAT', rows=3, cols=2)"
        assert repr(hdul[2]) == (
            "TensorHDU(name='SCI', shape=(10, 30), dtype=float32, compression='RICE_1')"
        )
        assert repr(hdul[1].materialize()) == "TableHDU(name='CAT', rows=3, cols=2)"
        assert "RICE_1" in hdul[2]._repr_html_()


def test_header_repr_is_cards(mef):
    header = torchfits.read_header(mef, 0)
    lines = repr(header).splitlines()
    assert lines[0].startswith("SIMPLE  =                    T")
    assert any(line.startswith("NAXIS1  =                    4") for line in lines)
    assert repr(torchfits.Header()) == "Header()"


def test_long_header_repr_is_truncated_and_str_is_complete():
    header = torchfits.Header([(f"KEY{i}", i, "") for i in range(100)])
    lines = repr(header).splitlines()
    assert len(lines) == torchfits.Header._REPR_CARDS + 1
    assert lines[-1] == "... 60 more cards (print(header) shows all)"
    assert len(str(header).splitlines()) == 100
    # Still a dict for code that wants one.
    assert dict(header)["KEY99"] == 99


def test_an_unnamed_extension_is_not_listed_as_primary(tmp_path):
    # info() and the HDU reprs named every HDU without EXTNAME "PRIMARY".
    path = str(tmp_path / "unnamed.fits")
    torchfits.write(path, [torch.zeros(2, 2), torch.ones(3, 3)])
    torchfits.insert_hdu(path, {"X": np.arange(3)}, 2)
    with torchfits.open(path) as hdul:
        rows = [line.split() for line in repr(hdul).splitlines()[2:]]
        assert rows[0][:3] == ["0", "PRIMARY", "PrimaryHDU"]
        assert rows[1][:2] == ["1", "ImageHDU"]
        assert rows[2][0] == "2" and "TableHDU" in rows[2]
        html = hdul._repr_html_()
        assert html.count("PRIMARY") == 1
        assert repr(hdul[1]) == "TensorHDU(name='', shape=(3, 3), dtype=float32)"
        assert "PRIMARY" not in hdul[1]._repr_html_()


def test_a_named_primary_is_still_the_primary_hdu(tmp_path):
    path = str(tmp_path / "named.fits")
    torchfits.write(path, torch.zeros(2, 2), header={"EXTNAME": "MAIN"})
    with torchfits.open(path) as hdul:
        assert repr(hdul).splitlines()[2].split()[:3] == ["0", "MAIN", "PrimaryHDU"]
