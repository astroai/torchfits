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


def test_header_normalize_takes_the_bitpix_of_a_compressed_image(
    tmp_path: Path,
) -> None:
    # A tile-compressed HDU's BITPIX (8) is its table's; the image reads with
    # ZBITPIX. FITSHeaderNormalize took BITPIX: an int16 image was mapped by
    # the uint8 range ([-32768, 32767] came out as [-128.5, 128.5]) and a
    # float image was divided by 255 instead of passed through.
    image = np.array([[-32768, 0], [100, 32767]], dtype=np.int16)
    plain, ints, floats = (str(tmp_path / n) for n in ("p.fits", "i.fits", "f.fits"))
    torchfits.write(plain, image, overwrite=True)
    torchfits.write(ints, image, compress="RICE", overwrite=True)
    torchfits.write(floats, image.astype(np.float32), compress="GZIP_1", overwrite=True)
    want = FITSHeaderNormalize.from_path(plain, 0)(torchfits.read(plain)).numpy()
    for path, bitpix in ((ints, 16), (floats, -32)):
        data = torchfits.read(path, hdu=1)
        for norm in (
            FITSHeaderNormalize.from_path(path, 1),
            FITSHeaderNormalize(torchfits.read_header(path, 1)),
        ):
            assert norm.bitpix == bitpix
            got = norm(data).numpy()
            if bitpix > 0:
                np.testing.assert_array_equal(got, want)
            else:
                np.testing.assert_array_equal(got, data.numpy())
