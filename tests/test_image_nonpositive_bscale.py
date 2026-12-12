"""A negative or zero integer BSCALE whose scaled values fit the stored type.

CFITSIO's fits_get_img_equivtype reports the storage type for int16 or
int32 pixels with BSCALE = -1, BZERO = -1 (the values -1 - s fit it) and
for BSCALE = 0 with a BZERO that fits it (every pixel is BZERO), and the
scale detection took that answer for "unscaled": read() and read_subset()
returned the stored integers, while DataView.dtype said float and
open()[hdu].data returned the scaled values.
"""

import numpy as np
import pytest

import torchfits


def _image(path, bitpix, hdu, bscale, bzero):
    stored = (np.arange(48 * 64) % 200).reshape(48, 64).astype(f">i{bitpix // 8}")
    cards = [
        "XTENSION= 'IMAGE   '" if hdu else "SIMPLE  =                    T",
        f"BITPIX  = {bitpix:20d}",
        "NAXIS   =                    2",
        "NAXIS1  =                   64",
        "NAXIS2  =                   48",
        *(
            ["PCOUNT  =                    0", "GCOUNT  =                    1"]
            if hdu
            else []
        ),
        f"BSCALE  = {bscale:20d}",
        f"BZERO   = {bzero:20d}",
    ]
    blocks = [cards]
    if hdu:
        primary = [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
            "EXTEND  =                    T",
        ]
        blocks.insert(0, primary)
    out = b""
    for block in blocks:
        text = "".join(c.ljust(80) for c in [*block, "END"]).encode("ascii")
        out += text + b" " * (-len(text) % 2880)
    data = stored.tobytes()
    path.write_bytes(out + data + b"\0" * (-len(data) % 2880))
    return bzero + bscale * stored.astype(np.float64)


@pytest.mark.parametrize("hdu", [0, 1])
@pytest.mark.parametrize(
    "bitpix, bscale, bzero, dtype",
    [
        (16, -1, -1, np.float32),
        (32, -1, -1, np.float64),
        (16, 0, 5, np.float32),
        # 100000 is outside the int16 and uint16 ranges, so it "fits" int32.
        (32, 0, 100000, np.float64),
    ],
)
def test_nonpositive_bscale_is_applied(tmp_path, bitpix, bscale, bzero, dtype, hdu):
    path = tmp_path / "img.fits"
    want = _image(path, bitpix, hdu, bscale, bzero).astype(dtype)
    path = str(path)
    reads = {
        "read": torchfits.read(path, hdu=hdu),
        "read uncached": torchfits.read(path, hdu=hdu, mmap=False, use_cache=False),
        "read_subset": torchfits.read_subset(path, hdu, 0, 0, 64, 48),
    }
    with torchfits.open(path) as hdul:
        reads["data"] = hdul[hdu].data[0:48, 0:64]
        view_dtype = hdul[hdu].data.dtype
    wrong = {
        name: (str(got.dtype), got.reshape(-1)[:3].tolist())
        for name, got in reads.items()
        if got.numpy().dtype != dtype or not np.array_equal(got.numpy(), want)
    }
    assert not wrong, f"want {dtype.__name__} {want.reshape(-1)[:3].tolist()}: {wrong}"
    assert view_dtype == reads["read"].dtype
