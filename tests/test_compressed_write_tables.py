"""compress= compresses image HDUs only: a table HDU is written as without it."""

import numpy as np
import pytest

import torchfits


def _table():
    return {
        "pairs": np.array([["ab", "c"], ["def", ""], ["g", "hi"]]),
        "u16": np.array([0, 1, 65535], dtype=np.uint16),
        "masked": np.ma.MaskedArray(
            np.array([1, 2, 3], np.int64), mask=[False, True, False]
        ),
        "flags": [True, None, False],
        "vla": [np.arange(2.0), np.arange(3.0), np.arange(0.0)],
        "cells": np.arange(6, dtype=np.float32).reshape(3, 2),
        "name": np.array(["x", "yy", "zzz"]),
    }


def _write(form, path, compress):
    data = _table()
    if form == "HDUList":
        data = torchfits.HDUList([torchfits.TableHDU(data)])
    torchfits.write(path, data, compress=compress, overwrite=True)


def _hdu1(path):
    hdr = torchfits.read_header(path, 1)
    # The same cards; the dict writer orders TDIMn before the scale cards.
    cards = sorted(
        repr(tuple(c[:2])) for c in hdr.cards if c[0] not in ("CHECKSUM", "DATASUM")
    )
    values = torchfits.table.read(path, hdu=1, shape_cells=True).to_pydict()
    return cards, repr(values)


@pytest.mark.parametrize("form", ["dict", "HDUList"])
def test_compress_writes_a_table_hdu_as_without_it(tmp_path, form):
    # The compressing writer gave the native table writer no schema: string
    # cells lost their TDIM, so each row read back as one joined string.
    plain, packed = str(tmp_path / "plain.fits"), str(tmp_path / "packed.fits")
    _write(form, plain, compress=False)
    _write(form, packed, compress=True)
    assert _hdu1(packed) == _hdu1(plain)
    assert torchfits.read_header(packed, 1)["TDIM1"] == "(3,2)"
