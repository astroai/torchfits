"""``lupton_rgb`` picks its working dtype from all three bands.

It looked at the red band alone: a float32 r with float64 g and b computed
in float32 (the float64 bands rounded) and returned float32, where the
reference promises that mixed bands promote.

A band given as a list of floats is converted to the working dtype directly
(through torch's float32 it lost the precision float64 keeps) and counts as
float64, as the reference says: three such lists, or one beside float32
bands, computed in float32. A NumPy band in big-endian byte order (an
astropy FITS read) or with a negative stride is accepted (torch refused
both), by ``rgb`` as well.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from torchfits.transforms import lupton_rgb, rgb

BASE = torch.linspace(0.1, 50.0, 64, dtype=torch.float64).reshape(8, 8)
# Offsets float32 cannot hold: computing in float32 rounds them away.
BANDS = [BASE, BASE + 1e-9, BASE * 1.5 + 3e-9]


@pytest.mark.parametrize("single", [0, 1, 2], ids=["r", "g", "b"])
def test_one_float32_band_among_float64_promotes(single):
    bands = list(BANDS)
    bands[single] = bands[single].to(torch.float32)
    out = lupton_rgb(*bands)
    assert out.dtype == torch.float64
    reference = lupton_rgb(
        *[
            b.to(torch.float32).to(torch.float64) if i == single else b
            for i, b in enumerate(BANDS)
        ]
    )
    assert torch.equal(out, reference)


def test_three_float32_bands_stay_float32():
    out = lupton_rgb(*[b.to(torch.float32) for b in BANDS])
    assert out.dtype == torch.float32


@pytest.mark.parametrize("lists", [1, 2, 3])
def test_list_bands_keep_float64_precision(lists):
    bands = [b.tolist() if i < lists else b for i, b in enumerate(BANDS)]
    out = lupton_rgb(*bands)
    assert out.dtype == torch.float64
    assert torch.equal(out, lupton_rgb(*BANDS))


def test_list_and_number_bands_are_float64_data():
    float32 = [b.to(torch.float32).numpy() for b in BANDS]
    assert lupton_rgb(*float32).dtype == torch.float32
    assert lupton_rgb(*float32[:2], BANDS[2].tolist()).dtype == torch.float64
    assert lupton_rgb(1.5, 2.5, 3.5).dtype == torch.float64


@pytest.mark.parametrize(
    "convert",
    [
        lambda a: a.astype(">f8"),
        lambda a: np.ascontiguousarray(a[::-1])[::-1],
    ],
    ids=["big-endian", "negative-stride"],
)
def test_numpy_bands_of_any_byte_order_or_stride(convert):
    arrays = [b.numpy() for b in BANDS]
    out = lupton_rgb(*[convert(a) for a in arrays])
    assert torch.equal(out, lupton_rgb(*arrays))


def test_zero_d_big_endian_bands_keep_their_shape():
    # The byte-order copy made a 0-d band (1,): a (1, 3) result, and a shape
    # error next to native 0-d bands.
    native = lupton_rgb(*[np.array(v) for v in (1.5, 2.5, 3.5)])
    big = lupton_rgb(*[np.array(v, dtype=">f8") for v in (1.5, 2.5, 3.5)])
    mixed = lupton_rgb(np.array(1.5), np.array(2.5, dtype=">f8"), np.array(3.5))
    assert native.shape == big.shape == mixed.shape == (3,)
    assert torch.equal(big, native) and torch.equal(mixed, native)


@pytest.mark.parametrize("bands", [1, 3], ids=["stack", "bands"])
def test_rgb_takes_big_endian_numpy_bands(bands):
    arrays = [b.numpy() for b in BANDS]
    native = [np.stack(arrays)] if bands == 1 else arrays
    big = [a.astype(">f8") for a in native]
    assert torch.equal(rgb(*big), rgb(*native))
