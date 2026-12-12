"""An image header with PCOUNT > 0 (non-standard outside random groups)
puts that many parameter values in front of the pixels, and CFITSIO reads
the image from after them. The raw pread and mmap paths read from the start
of the data unit: read(), read_subset(), open_subset_reader() and
to_tensor() returned the parameters as the first pixels and the image
shifted by PCOUNT, while open()[hdu].data, read through CFITSIO, was right.
Such images now read through CFITSIO on every path. torchfits never writes
one, so the files are written by hand.
"""

import numpy as np
import pytest

import torchfits

COLS, ROWS = 64, 48
PARAMS = [111, 99, 77]  # the PCOUNT values before the pixels
STORED = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4"}
UNSIGNED = ("BSCALE  =                    1", "BZERO   =                32768")
SCALED = ("BSCALE  =                  2.5", "BZERO   =                   -3")

# name -> (BITPIX, extra header cards)
CASES = {
    "uint8": (8, ()),
    "int16": (16, ()),
    "uint16": (16, UNSIGNED),
    "int32": (32, ()),
    "float32": (-32, ()),
    "scaled_int16": (16, SCALED),
}


def _block(cards):
    text = "".join(c.ljust(80) for c in [*cards, "END"]).encode("ascii")
    return text + b" " * (-len(text) % 2880)


def _write(path, bitpix, extra, hdu):
    """Write the image after PCOUNT parameters; return its stored pixels."""
    dtype = np.dtype(STORED[bitpix])
    pixels = (np.arange(ROWS * COLS) % 251).reshape(ROWS, COLS).astype(dtype)
    cards = [
        "XTENSION= 'IMAGE   '" if hdu else "SIMPLE  =                    T",
        f"BITPIX  = {bitpix:20d}",
        "NAXIS   =                    2",
        f"NAXIS1  = {COLS:20d}",
        f"NAXIS2  = {ROWS:20d}",
        f"PCOUNT  = {len(PARAMS):20d}",
        "GCOUNT  =                    1",
        *extra,
    ]
    data = np.array(PARAMS, dtype=dtype).tobytes() + pixels.tobytes()
    out = _block(cards) + data + b"\0" * (-len(data) % 2880)
    if hdu:
        primary = [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
            "EXTEND  =                    T",
        ]
        out = _block(primary) + out
    path.write_bytes(out)
    return pixels.astype(dtype.newbyteorder("="))


def _decoded(stored, extra):
    if extra == UNSIGNED:
        return (stored.astype(np.int32) + 32768).astype(np.uint16)
    if extra == SCALED:
        return (stored.astype(np.float64) * 2.5 - 3).astype(np.float32)
    return stored


def _to_tensor(path, hdu):
    with torchfits.open(path) as hdul:
        return hdul[hdu].to_tensor()


def _data_view(path, hdu):
    with torchfits.open(path) as hdul:
        return hdul[hdu].data[5:30, 3:40]


def _subset_reader(path, hdu):
    with torchfits.open_subset_reader(path, hdu) as reader:
        return reader.read_subset(3, 5, 40, 30)


CUT = (slice(5, 30), slice(3, 40))
READS = {
    "read": (lambda p, h: torchfits.read(p, hdu=h), None),
    "read mmap": (lambda p, h: torchfits.read(p, hdu=h, mmap=True), None),
    "read uncached": (
        lambda p, h: torchfits.read(p, hdu=h, mmap=False, use_cache=False),
        None,
    ),
    "to_tensor": (_to_tensor, None),
    "read_subset": (lambda p, h: torchfits.read_subset(p, h, 3, 5, 40, 30), CUT),
    "open_subset_reader": (_subset_reader, CUT),
    "data": (_data_view, CUT),
}


@pytest.mark.parametrize("hdu", [0, 1])
@pytest.mark.parametrize("name", list(CASES))
def test_pcount_parameters_are_not_read_as_pixels(tmp_path, name, hdu):
    bitpix, extra = CASES[name]
    file = tmp_path / f"{name}.fits"
    stored = _write(file, bitpix, extra, hdu)
    path = str(file)
    want = _decoded(stored, extra)
    wrong = {}
    for label, (read, box) in READS.items():
        got = read(path, hdu).numpy()
        expected = want if box is None else want[box]
        if got.dtype != expected.dtype or not np.array_equal(got, expected):
            wrong[label] = got.reshape(-1)[:4].tolist()
    for mmap in (True, False):
        got = torchfits.read(path, hdu=hdu, mmap=mmap, raw_scale=True).numpy()
        if not np.array_equal(got, stored):
            wrong[f"read raw_scale mmap={mmap}"] = got.reshape(-1)[:4].tolist()
    assert not wrong, f"first pixels {want.reshape(-1)[:4].tolist()}, got {wrong}"
