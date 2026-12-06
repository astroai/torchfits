"""Uncompressed images from 2 MiB up are pread in 512 KiB pieces on the core
pool, each converted while in cache; smaller ones in one pread and one pass
(``pread_converted`` in ``fits_detail.h``). Every stored type and FITS
integer convention must read the same pixels as the mapped path, in the
primary HDU and an extension, below the pool's threshold and above it at a
size that ends mid-piece. Float images go there only from 2 MiB up, with
more than one thread and without BSCALE/BZERO; the others are read by
CFITSIO.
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
WIDTH = 1031  # rows of 1031 pixels never end on a piece boundary
SIZES = {"small": 300_000, "below_pool": 1_300_000, "pool": 2_700_000}


def _image(dtype: torch.dtype, nbytes: int) -> torch.Tensor:
    elem = torch.empty((), dtype=dtype).element_size()
    rows = -(-nbytes // (WIDTH * elem))
    rng = np.random.default_rng(7)
    if dtype.is_floating_point:
        values = rng.standard_normal((rows, WIDTH))
        return torch.from_numpy(values).to(dtype)
    info = torch.iinfo(dtype)
    values = rng.integers(
        info.min, info.max, size=(rows, WIDTH), dtype=np.int64, endpoint=True
    )
    return torch.from_numpy(values).to(dtype)


@pytest.mark.parametrize("hdu", [0, 1])
@pytest.mark.parametrize("size", list(SIZES), ids=str)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_pieces_read_the_same_pixels_as_the_map(tmp_path, dtype, size, hdu):
    data = _image(dtype, SIZES[size])
    path = str(tmp_path / "image.fits")
    torchfits.write(path, data if hdu == 0 else [torch.zeros(0), data])
    pread = torchfits.read(path, hdu=hdu, mmap=False)
    mapped = torchfits.read(path, hdu=hdu, mmap=True)
    assert pread.dtype == dtype
    torch.testing.assert_close(pread, data, rtol=0, atol=0)
    torch.testing.assert_close(mapped, data, rtol=0, atol=0)


def test_reads_from_many_threads_at_once(tmp_path):
    """Concurrent large reads share the pool: a read issued from inside
    another one's pieces runs its own pieces inline."""
    from concurrent.futures import ThreadPoolExecutor

    images = [_image(torch.float32, SIZES["pool"] + 4096 * k) for k in range(6)]
    paths = []
    for k, data in enumerate(images):
        paths.append(str(tmp_path / f"image{k}.fits"))
        torchfits.write(paths[-1], data)
    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda p: torchfits.read(p, mmap=False), paths * 3))
    for k, out in enumerate(got):
        torch.testing.assert_close(out, images[k % 6], rtol=0, atol=0)


def _fits_bytes(cards: list[str], data_be: bytes) -> bytes:
    header = "".join(c.ljust(80) for c in [*cards, "END"]).encode("ascii")
    header += b" " * (-len(header) % 2880)
    return header + data_be + b"\0" * (-len(data_be) % 2880)


@pytest.mark.parametrize("size", ["small", "pool"], ids=str)
def test_scaled_float_images_stay_float32(tmp_path, size):
    """A BITPIX -32 image with BSCALE/BZERO reads as float32 with the scale
    applied (in double, then rounded), small or large, through every full
    read entry: the raw paths only take unscaled floats."""
    raw = _image(torch.float32, SIZES[size]).numpy()
    rows, width = raw.shape
    path = tmp_path / "scaled.fits"
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                  -32",
        "NAXIS   =                    2",
        f"NAXIS1  = {width:20d}",
        f"NAXIS2  = {rows:20d}",
        "BSCALE  =                  2.5",
        "BZERO   =                 -3.0",
    ]
    path.write_bytes(_fits_bytes(cards, raw.astype(">f4").tobytes()))
    want = torch.from_numpy((raw.astype(np.float64) * 2.5 - 3.0).astype(np.float32))
    from torchfits import _C

    readers = {
        "read": lambda mmap: torchfits.read(str(path), mmap=mmap),
        "read_full_cached": lambda mmap: _C.read_full_cached(str(path), 0, mmap),
        "read_full_nocache": lambda mmap: _C.read_full_nocache(str(path), 0, mmap),
    }
    for name, read in readers.items():
        for mmap in (False, True, False):  # the third read is served from caches
            got = read(mmap)
            assert got.dtype == torch.float32, name
            torch.testing.assert_close(got, want, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_large_compressed_float_images_decode(tmp_path, dtype):
    data = _image(dtype, SIZES["pool"])
    path = str(tmp_path / "compressed.fits")
    torchfits.write(path, data, compress="GZIP_1")
    for mmap in (False, True):
        got = torchfits.read(path, hdu=1, mmap=mmap)
        assert got.dtype == dtype
        torch.testing.assert_close(got, data, rtol=0, atol=0)


def test_one_thread_reads_the_same_pixels(tmp_path):
    """With TORCHFITS_NUM_THREADS=1 an image above the pool's threshold is
    one pread and one pass (CFITSIO for floats): the same pixels."""
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        f"""
        import sys, torch, torchfits
        sys.path.insert(0, {os.path.dirname(__file__)!r})
        from test_image_pread_pieces import DTYPES, SIZES, _image
        for k, dtype in enumerate(DTYPES):
            data = _image(dtype, SIZES["pool"])
            path = {str(tmp_path)!r} + f"/image{{k}}.fits"
            torchfits.write(path, data)
            got = torchfits.read(path, mmap=False)
            assert got.dtype == dtype, (dtype, got.dtype)
            assert torch.equal(got, data), dtype
        """
    )
    env = {**os.environ, "TORCHFITS_NUM_THREADS": "1"}
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
