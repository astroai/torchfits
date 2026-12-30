"""Compressed images that may need more than 2 GiB have 64-bit offsets.

With the 32-bit ones (``1PB``), CFITSIO stopped with status 412 at 4 GiB,
and astropy, which reads them as signed, crashed for the tiles after 2 GiB.
"""

from __future__ import annotations

import pytest
import torch

import torchfits
import torchfits._C as cpp


@pytest.mark.parametrize(
    ("codec", "code", "form", "shape", "dtype", "long"),
    [
        ("RICE_1", 11, "1QB", (2**16, 2**14), "int16", True),
        ("RICE_1", 11, "1PB", (2**14, 2**14), "int16", False),
        ("RICE_1", 11, "1QB", (2**16, 2**14), "float32", True),
        ("PLIO_1", 31, "1QI", (2**15, 2**14), "int16", True),
        ("PLIO_1", 31, "1PI", (2**12, 2**14), "int16", False),
    ],
)
def test_offsets_of_large_images(tmp_path, codec, code, form, shape, dtype, long):
    path = str(tmp_path / "large.fits")
    # The header alone: no pixels are written.
    out = cpp.ImageStreamWriter(path, list(shape), dtype, code, None, None, 0)
    del out
    header = torchfits.read_header(path, 1, decompress=False)
    assert header["ZCMPTYPE"] == codec
    assert header["TFORM1"].startswith(form)


def test_one_large_image_leaves_the_next_as_it_is(tmp_path):
    path = str(tmp_path / "small.fits")
    torchfits.write(path, torch.zeros(40, 50), compress="RICE_1")
    header = torchfits.read_header(path, 1, decompress=False)
    assert header["TFORM1"].startswith("1PB")
