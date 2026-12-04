"""read_subset reads its window with row preads; a subset reader maps the image.

Both must return the same pixels for every stored type and FITS integer
convention, in the primary HDU and in an extension, for windows inside the
image, full-width windows (one contiguous pread), windows clamped at the
edges, and single pixels.
"""

import numpy as np
import pytest
import torch

import torchfits

DTYPES = [
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.uint16,
    torch.int32,
    torch.uint32,
    torch.int64,
    torch.float32,
    torch.float64,
]
SHAPE = (23, 37)
BOXES = [
    (0, 0, 37, 23),  # the whole image
    (3, 4, 20, 17),
    (0, 5, 37, 9),  # full-width rows
    (30, 20, 50, 40),  # clamped at the far corner
    (-5, -5, 3, 3),  # clamped at the origin
    (36, 22, 37, 23),  # the last pixel
]


def _image(dtype: torch.dtype) -> torch.Tensor:
    rng = np.random.default_rng(7)
    if dtype.is_floating_point:
        return torch.from_numpy(rng.standard_normal(SHAPE)).to(dtype)
    info = torch.iinfo(dtype)
    values = rng.integers(info.min, info.max, size=SHAPE, dtype=np.int64, endpoint=True)
    return torch.from_numpy(values).to(dtype)


@pytest.mark.parametrize("hdu", [0, 1])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_read_subset_matches_the_subset_reader(tmp_path, dtype, hdu):
    data = _image(dtype)
    path = str(tmp_path / "image.fits")
    torchfits.write(path, data if hdu == 0 else [torch.zeros(0), data])
    with torchfits.open_subset_reader(path, hdu=hdu) as reader:
        for box in BOXES:
            x1, y1, x2, y2 = box
            got = torchfits.read_subset(path, hdu, *box)
            assert got.dtype == dtype
            torch.testing.assert_close(got, reader(*box), rtol=0, atol=0)
            want = data[max(y1, 0) : min(y2, SHAPE[0]), max(x1, 0) : min(x2, SHAPE[1])]
            torch.testing.assert_close(got, want, rtol=0, atol=0)
