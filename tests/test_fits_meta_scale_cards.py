"""The header transforms take BSCALE / BZERO as the image read does.

``FITSHeaderScale`` and ``FITSHeaderNormalize`` took ``float()`` of the
values: ``BSCALE = F`` became 0.0 (``FITSHeaderNormalize`` mapped every pixel
to 0; ``FITSHeaderScale`` raised "bscale must be non-zero, got 0.0") and a
quoted ``'2.0'`` became 2.0, which the transform applied. The read, as
CFITSIO, takes neither as a number (it scales by 1 and still adds BZERO), so
a transform built from such a card refuses it, as a non-numeric card always
was refused, and says what the read applies instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import torchfits
from torchfits.transforms import FITSHeaderNormalize, FITSHeaderScale

CARDS = {
    "logical": ["BSCALE  =                    F", "BZERO   =                    5"],
    "quoted": ["BSCALE  = '2.0'", "BZERO   =                    5"],
}
REFUSED = (
    r"BSCALE=(F|'2\.0')( in .*)? is not numeric \(the image read applies BSCALE = 1"
)


def _int16_image(path: Path, cards: list[str]) -> str:
    head = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    2",
        "NAXIS1  =                    2",
        "NAXIS2  =                    2",
        *cards,
        "END",
    ]
    text = "".join(card.ljust(80) for card in head).encode("ascii")
    text += b" " * (-len(text) % 2880)
    data = np.array([1, 2, 3, 4], dtype=">i2").tobytes()
    path.write_bytes(text + data + b"\0" * (-len(data) % 2880))
    return str(path)


@pytest.mark.parametrize("name", list(CARDS))
def test_header_transforms_refuse_a_card_the_read_ignores(
    tmp_path: Path, name: str
) -> None:
    path = _int16_image(tmp_path / "f.fits", CARDS[name])
    # The read scales the stored 1..4 by 1, not by the card.
    assert torchfits.read(path, use_cache=False).flatten().tolist() == [6, 7, 8, 9]
    header = torchfits.read_header(path)
    builders = {
        "FITSHeaderScale.from_header": lambda: FITSHeaderScale.from_header(header),
        "FITSHeaderScale.from_path": lambda: FITSHeaderScale.from_path(path),
        "FITSHeaderNormalize": lambda: FITSHeaderNormalize(header),
        "FITSHeaderNormalize.from_path": lambda: FITSHeaderNormalize.from_path(path),
    }
    for how, build in builders.items():
        with pytest.raises(ValueError, match=REFUSED):
            build()
    with pytest.raises(ValueError, match=f"in {path}"):
        FITSHeaderScale.from_path(path)


def test_header_scale_takes_the_quoted_number_a_compressed_read_takes() -> None:
    # fits_read_key reads a tile-compressed image's pair, quoted numbers too.
    header = {"ZIMAGE": True, "BSCALE": "2.0", "BZERO": 5}
    scaler = FITSHeaderScale.from_header(header)
    assert (scaler.bscale, scaler.bzero) == (2.0, 5.0)
    assert FITSHeaderNormalize({**header, "BITPIX": 16}).bscale == 2.0
