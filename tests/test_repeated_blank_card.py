"""A repeated BLANK nulls the pixels CFITSIO nulls, in copies and random groups.

CFITSIO opens an image HDU (and a random-groups array) with the last card of
a repeated BLANK, as of a repeated BSCALE or BZERO (ffgphd keeps each card
it reads), and every image read follows it. A rewrite of the image kept the
writer's first card, so the copy of stored [[1, 2], [3, 4]] under BLANK = 1
then BLANK = 2 read [[nan, 2], [3, 4]] where the source read
[[1, nan], [3, 4]], and the random-groups decoder nulled by the first card.
That decoder also scaled by a quoted BSCALE = '2.0', which CFITSIO reads as
no number (scale 1), as every image read does.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import torchfits


def _card(text: str) -> bytes:
    return text.ljust(80).encode("ascii")


def _write(path: Path, cards: list[str], stored: list[int]) -> str:
    header = b"".join(_card(c) for c in [*cards, "END"]).ljust(2880)
    path.write_bytes(
        header + np.array(stored, dtype=">i2").tobytes().ljust(2880, b"\0")
    )
    return str(path)


IMAGE = [
    "SIMPLE  =                    T",
    "BITPIX  =                   16",
    "NAXIS   =                    2",
    "NAXIS1  =                    2",
    "NAXIS2  =                    2",
]
GROUPS = [
    "SIMPLE  =                    T",
    "BITPIX  =                   16",
    "NAXIS   =                    2",
    "NAXIS1  =                    0",
    "NAXIS2  =                    2",
    "GROUPS  =                    T",
    "PCOUNT  =                    1",
    "GCOUNT  =                    2",
]
BLANKS = ["BLANK   =                    1", "BLANK   =                    2"]


def _nan_as_none(rows: list[list[float]]) -> list[list[float | None]]:
    return [[None if math.isnan(v) else v for v in row] for row in rows]


@pytest.mark.parametrize("compress", [False, "RICE"])
def test_a_rewrite_nulls_the_pixels_the_read_nulls(
    tmp_path: Path, compress: bool | str
) -> None:
    path = _write(tmp_path / "image.fits", IMAGE + BLANKS, [1, 2, 3, 4])
    read = torchfits.read(path, hdu=0)
    assert _nan_as_none(read.tolist()) == [[1.0, None], [3.0, 4.0]]
    out = str(tmp_path / "out.fits")
    with torchfits.open(path) as hdul:
        torchfits.write(out, hdul, overwrite=True, compress=compress)
    last = torchfits.read_num_hdus(out) - 1
    assert _nan_as_none(torchfits.read(out, hdu=last).tolist()) == [
        [1.0, None],
        [3.0, 4.0],
    ]


def test_random_groups_null_by_the_last_blank(tmp_path: Path) -> None:
    path = _write(tmp_path / "groups.fits", GROUPS + BLANKS, [100, 1, 2, 101, 3, 4])
    groups = torchfits.read(path)
    assert _nan_as_none(groups.data.tolist()) == [[1.0, None], [3.0, 4.0]]


def test_random_groups_take_a_quoted_bscale_as_no_number(tmp_path: Path) -> None:
    cards = GROUPS + ["BSCALE  = '2.0'", "BZERO   =                    5"]
    path = _write(tmp_path / "groups.fits", cards, [100, 1, 2, 101, 3, 4])
    with pytest.warns(UserWarning, match="BSCALE = '2.0' is not a number"):
        groups = torchfits.read(path)
    # CFITSIO scales by 1 and still adds BZERO, as for an image.
    assert groups.data.tolist() == [[6.0, 7.0], [8.0, 9.0]]
