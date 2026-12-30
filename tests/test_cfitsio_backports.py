"""Crafted inputs for CFITSIO fixes that extern/patches/ carries or carried.

Each case below is a file that crashed or read out of bounds in the vendored
cfitsio-4.7.0 (SIGFPE, SIGSEGV, stack smashing, or an AddressSanitizer
report) and now fails with a Python exception, or reads correctly. The
crafted reads run in a child interpreter so that a regression shows up as a
failed test with the child's signal instead of killing the test session.
Under the sanitizer workflow the child inherits LD_PRELOAD, so an
out-of-bounds read that happens to return garbage still fails there.

Each test names the extern/patches/ file whose fix it covers. CFITSIO 4.8.0 has
the fixes of some of them, whose patches are gone.
"""

from __future__ import annotations

import gzip
import struct
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

import torchfits

# --------------------------------------------------------------------------
# FITS building blocks


def _card(key: str, value: str | int | bool | None = None) -> bytes:
    if value is None:
        text = key
    elif isinstance(value, bool):
        text = f"{key:<8}= {'T' if value else 'F':>20}"
    elif isinstance(value, str):
        text = f"{key:<8}= {value!r:<20}"
    else:
        text = f"{key:<8}= {value:>20}"
    return text.ljust(80).encode("ascii")


def _header(cards: list[bytes]) -> bytes:
    payload = b"".join([*cards, _card("END")])
    return payload.ljust((len(payload) + 2879) // 2880 * 2880, b" ")


def _pad(data: bytes, fill: bytes = b"\0") -> bytes:
    return data.ljust((len(data) + 2879) // 2880 * 2880, fill)


_PRIMARY_NULL = _header(
    [
        _card("SIMPLE", True),
        _card("BITPIX", 8),
        _card("NAXIS", 0),
        _card("EXTEND", True),
    ]
)


def _parse_hdus(buf: bytes) -> list[tuple[int, dict[str, str]]]:
    """(data start, cards) for every HDU."""
    hdus = []
    pos = 0
    while pos < len(buf):
        cards: dict[str, str] = {}
        done = False
        while not done:
            block = buf[pos : pos + 2880]
            pos += 2880
            for i in range(36):
                card = block[i * 80 : (i + 1) * 80].decode("ascii")
                key = card[:8].strip()
                if key == "END":
                    done = True
                    break
                if card[8:10] == "= ":
                    value = card[10:].split("/")[0].strip()
                    cards[key] = value.strip("'").strip()
        hdus.append((pos, cards))
        naxis = int(cards.get("NAXIS", 0))
        size = 0
        if naxis:
            count = 1
            for i in range(1, naxis + 1):
                count *= int(cards[f"NAXIS{i}"])
            size = (
                abs(int(cards["BITPIX"])) // 8 * (int(cards.get("PCOUNT", 0)) + count)
            )
        pos += (size + 2879) // 2880 * 2880
    return hdus


def _run_child(code: str, *args: str, cwd: Path | None = None) -> str:
    """Run `code` in a fresh interpreter; fail on any signal or traceback."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=cwd,
    )
    assert result.returncode == 0, (
        f"child exited with {result.returncode} "
        f"(negative = killed by that signal)\n{result.stdout}\n{result.stderr}"
    )
    return result.stdout


# A read that must fail with an exception, not a crash or a silent result.
_EXPECT_ERROR = """
import sys
import torchfits
try:
    result = torchfits.read(sys.argv[1], hdu=int(sys.argv[2]))
except (RuntimeError, OSError, ValueError) as exc:
    print("RAISED", type(exc).__name__, exc)
else:
    print("READ", tuple(result.shape))
"""


def _assert_read_raises(target: str, hdu: int = 0, cwd: Path | None = None) -> str:
    out = _run_child(_EXPECT_ERROR, target, str(hdu), cwd=cwd)
    assert out.startswith("RAISED"), out
    return out


# --------------------------------------------------------------------------
# Tile-compressed images (RICE_1, HCOMPRESS_1)


def _compressed_tile(path: Path) -> tuple[int, int, int, str]:
    """(descriptor position, tile length, tile heap position, TFORM)."""
    buf = path.read_bytes()
    data_start, cards = next(h for h in _parse_hdus(buf) if h[1].get("ZIMAGE") == "T")
    assert cards["TTYPE1"] == "COMPRESSED_DATA", cards
    tform = cards["TFORM1"]
    code = ">qq" if "Q" in tform else ">ii"
    length, offset = struct.unpack_from(code, buf, data_start)
    heap = data_start + int(
        cards.get("THEAP", int(cards["NAXIS1"]) * int(cards["NAXIS2"]))
    )
    return data_start, length, heap + offset, tform


def _write_compressed(path: Path, dtype: torch.dtype, algorithm: str) -> Path:
    data = (torch.arange(64 * 64) % 97 * 3).reshape(64, 64).to(dtype)
    torchfits.write(str(path), data, compress=algorithm, tile_shape=(64, 64))
    return path


def _truncate_tile(path: Path) -> None:
    descriptor, length, _, tform = _compressed_tile(path)
    code = ">qq" if "Q" in tform else ">ii"
    buf = bytearray(path.read_bytes())
    _, offset = struct.unpack_from(code, buf, descriptor)
    # Half the compressed bytes: the decoder needs the rest and, unpatched,
    # read on past the end of the tile buffer to find them.
    struct.pack_into(code, buf, descriptor, length // 2, offset)
    path.write_bytes(bytes(buf))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.int32])
def test_truncated_rice_tile_raises(tmp_path: Path, dtype: torch.dtype) -> None:
    """ricecomp-input-bounds: uint8/int16/int32 exercise fits_rdecomp_byte,
    fits_rdecomp_short and fits_rdecomp."""
    path = _write_compressed(tmp_path / "rice.fits", dtype, "RICE_1")
    _truncate_tile(path)
    _assert_read_raises(str(path), hdu=1)


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_truncated_hcompress_tile_raises(tmp_path: Path, dtype: torch.dtype) -> None:
    """hdecompress-input-bounds: int16 -> fits_hdecompress, int32 ->
    fits_hdecompress64."""
    path = _write_compressed(tmp_path / "hcomp.fits", dtype, "HCOMPRESS_1")
    _truncate_tile(path)
    _assert_read_raises(str(path), hdu=1)


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_hcompress_tile_with_zero_ny_raises(tmp_path: Path, dtype: torch.dtype) -> None:
    """hdecompress-input-bounds: an H-compress stream is magic(2) nx(4) ny(4)
    ...; ny == 0 divided by zero in decode() (SIGFPE on x86)."""
    path = _write_compressed(tmp_path / "hcomp-ny0.fits", dtype, "HCOMPRESS_1")
    _, _, tile, _ = _compressed_tile(path)
    buf = bytearray(path.read_bytes())
    assert buf[tile : tile + 2] == b"\xdd\x99"
    buf[tile + 6 : tile + 10] = b"\0\0\0\0"
    path.write_bytes(bytes(buf))
    _assert_read_raises(str(path), hdu=1)


# CFITSIO's own encoder on one row of 24 pixels, (i * i * 7) % 61 - 30. It writes
# no such tile into a file, but reads one.
_ONE_ROW = bytes.fromhex(
    "dd99000000010000001800000000ffffffffffffff80080600f76d2b004448004c0c4400"
    "08cc0004c088fb69a6bfeff811110201112310210130033201302030303feffbfeffbfef"
    "fbfe00022954"
)


def _one_row_of_codes(columns: int) -> bytes:
    """One row whose quadrant without rows has a bit plane of many codes."""
    header = struct.pack(">2s3iq3B", b"\xdd\x99", 1, columns, 0, 0, 0, 1, 0)
    bitmap = (columns // 2 + 1) // 2  # nybbles of the other such quadrant
    return header + bytes((bitmap + 2) // 2)[:-1] + b"\x0f" + b"\xff" * columns


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
@pytest.mark.parametrize("columns", [24, 2000])
def test_hcompress_tile_with_one_row(
    tmp_path: Path, dtype: torch.dtype, columns: int
) -> None:
    """hdecompress-empty-quadrant: the codes of a quadrant without rows were
    written past the end of a scratch array of 0 bytes (a heap overflow)."""
    path = tmp_path / "hcomp-row.fits"
    noise = torch.randint(-20000, 20000, (4, columns), dtype=dtype)
    torchfits.write(path, noise, compress="HCOMPRESS_1", tile_shape=(4, columns))
    _, length, tile, _ = _compressed_tile(path)
    stream = _ONE_ROW if columns == 24 else _one_row_of_codes(columns)
    assert len(stream) <= length
    buf = bytearray(path.read_bytes())
    buf[tile : tile + len(stream)] = stream
    for name in (b"ZNAXIS2 ", b"ZTILE2  "):
        card = buf.index(name + b"=")
        buf[card + 10 : card + 30] = b"%20d" % 1
    path.write_bytes(bytes(buf))
    out = _run_child(
        """
        import sys
        import torchfits
        for _ in range(20):
            try:
                pixels = torchfits.read(sys.argv[1], hdu=1).tolist()
            except RuntimeError as exc:
                pixels = str(exc)
        print(pixels)
        """,
        str(path),
    )
    if columns == 24:
        assert out.split("\n")[0] == str([[i * i * 7 % 61 - 30 for i in range(24)]])


@pytest.mark.parametrize("dtype, planes", [(torch.int16, 32), (torch.int32, 64)])
def test_hcompress_tile_with_too_many_bit_planes(
    tmp_path: Path, dtype: torch.dtype, planes: int
) -> None:
    """hdecompress-too-many-planes: the decoder shifted by more bits than a value
    has, and the read gave wrong pixels without an error."""
    path = tmp_path / "hcomp-planes.fits"
    noise = torch.randint(-20000, 20000, (4, 200), dtype=dtype)
    torchfits.write(path, noise, compress="HCOMPRESS_1", tile_shape=(4, 200))
    _, length, tile, _ = _compressed_tile(path)
    header = struct.pack(">2s3iq3B", b"\xdd\x99", 4, 200, 0, 0, planes, 0, 0)
    buf = bytearray(path.read_bytes())
    # Each plane says that it is stored as it is, and has no bits set.
    buf[tile : tile + length] = header.ljust(length, b"\0")
    path.write_bytes(bytes(buf))
    _assert_read_raises(str(path), hdu=1)


def _hdu(data: bytes, **keywords: object) -> bytes:
    cards = [f"{key:<8}= {value:>20}".ljust(80) for key, value in keywords.items()]
    header = "".join([*cards, "END"]).encode()
    return b"".join(
        [
            header.ljust(-(-len(header) // 2880) * 2880),
            data.ljust(-(-len(data) // 2880) * 2880, b"\0"),
        ]
    )


_TABLE = {
    "XTENSION": "'BINTABLE'",
    "BITPIX": 8,
    "NAXIS": 2,
    "NAXIS1": 8,
    "NAXIS2": 2,
    "PCOUNT": 0,
    "GCOUNT": 1,
    "TFIELDS": 1,
    "TFORM1": "'1K      '",
}
_IMAGE = {
    "XTENSION": "'IMAGE   '",
    "BITPIX": 8,
    "NAXIS": 2,
    "NAXIS1": 4,
    "NAXIS2": 4,
    "PCOUNT": 0,
    "GCOUNT": 1,
}


@pytest.mark.parametrize(
    "keywords",
    [
        _TABLE | {"NAXIS2": 2**61 + 2},  # 16 bytes in arithmetic modulo 2**64
        _TABLE | {"NAXIS2": 2**63 - 1},
        _TABLE | {"PCOUNT": 2**63 - 1},
        _IMAGE | {"NAXIS1": 2**33, "NAXIS2": 2**33},
        _IMAGE | {"GCOUNT": 2**60},
    ],
    ids=["rows", "most rows", "heap", "pixels", "groups"],
)
def test_data_unit_whose_size_overflows(tmp_path: Path, keywords: dict) -> None:
    """unit-size-overflow: the product of its sizes overflowed, and the bytes at
    some place in the file passed for the next HDU."""
    path = tmp_path / "huge.fits"
    primary = _hdu(b"", SIMPLE="T", BITPIX=8, NAXIS=0)
    path.write_bytes(primary + _hdu(bytes(16), **keywords) + _hdu(bytes(16), **_IMAGE))
    assert torchfits.read_num_hdus(str(path)) == 2
    with pytest.raises((RuntimeError, OSError)):
        torchfits.read(str(path), hdu=2)


def test_parameters_before_the_pixels_whose_size_overflows(tmp_path: Path) -> None:
    """unit-size-overflow: the pixels follow PCOUNT parameters of 8 bytes, whose
    size overflowed to 0, and the parameters passed for pixels."""
    path = tmp_path / "huge.fits"
    image = _IMAGE | {"BITPIX": 64, "PCOUNT": 2**61}
    primary = _hdu(b"", SIMPLE="T", BITPIX=8, NAXIS=0)
    path.write_bytes(primary + _hdu(bytes(128), **image))
    with pytest.raises((RuntimeError, OSError)):
        torchfits.read(str(path), hdu=1)


def test_unsigned_keyword_value_out_of_range() -> None:
    """unsigned-range-message: the message about the value was longer than its
    buffer. torchfits does not call the function, so this calls the library."""
    script = """
import ctypes, pathlib, torchfits._C
(library,) = pathlib.Path(torchfits._C.__file__).parent.glob("*torchfits_core.*")
cfitsio = ctypes.CDLL(str(library))
value, status = ctypes.c_ulonglong(), ctypes.c_int()
cfitsio.ffc2ujj(b"1234567890" * 3, ctypes.byref(value), ctypes.byref(status))
message = ctypes.create_string_buffer(81)
print(status.value)
while cfitsio.ffgmsg(message):
    print(message.value.decode())
"""
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines() == [
        "412",
        "Range Error in ffc2ujj converting string to unsigned longlong int: "
        "1234567890123",
    ]


def _image_of_one_tile(
    column: str, bitpix: int, count: int, data: bytes, **keywords: object
) -> bytes:
    """A compressed image of 40 pixels, whose tile is in *column*."""
    size = "E" if column == "UNCOMPRESSED_DATA" else "B"
    cards = _TABLE | {
        "NAXIS1": 16,
        "NAXIS2": 1,
        "PCOUNT": len(data),
        "TFIELDS": 2,
        "TTYPE1": "'COMPRESSED_DATA'" if column != "COMPRESSED_DATA" else "'UNUSED'",
        "TFORM1": "'1PB(0)  '",
        "TTYPE2": f"'{column}'",
        "TFORM2": f"'1P{size}({count})'",
        "ZIMAGE": "T",
        "ZCMPTYPE": "'GZIP_1  '",
        "ZBITPIX": bitpix,
        "ZNAXIS": 2,
        "ZNAXIS1": 40,
        "ZNAXIS2": 1,
        "ZTILE1": 40,
        "ZTILE2": 1,
    }
    primary = _hdu(b"", SIMPLE="T", BITPIX=8, NAXIS=0)
    descriptors = struct.pack(">4i", 0, 0, count, 0)
    return primary + _hdu(descriptors + data, **(cards | keywords))


_PIXELS = np.arange(4000, dtype=">f4")


def _gzipped(pixels: np.ndarray) -> tuple[int, bytes]:
    data = gzip.compress(pixels.tobytes())
    return len(data), data


def test_tiles_of_the_right_size(tmp_path: Path) -> None:
    """The images of the next test, with nothing wrong."""
    path = tmp_path / "tile.fits"
    pixels = _PIXELS[:40]
    for content in (
        _image_of_one_tile("UNCOMPRESSED_DATA", -32, 40, pixels.tobytes()),
        _image_of_one_tile("GZIP_COMPRESSED_DATA", -32, *_gzipped(pixels)),
        _image_of_one_tile(
            "GZIP_COMPRESSED_DATA", -64, *_gzipped(pixels.astype(">f8"))
        ),
    ):
        path.write_bytes(content)
        assert torchfits.read(str(path), hdu=1).tolist() == [list(range(40))]


def test_compressed_int64_image_with_a_scale(tmp_path: Path) -> None:
    """ztile-size: the read returned memory that nothing had set."""
    path = tmp_path / "int64.fits"
    data = _gzipped(_PIXELS[:40].astype(">i8"))
    scale = {"BSCALE": 0.5, "BZERO": 3}
    path.write_bytes(_image_of_one_tile("COMPRESSED_DATA", 64, *data, **scale))
    image = torchfits.read(str(path), hdu=1)
    assert image.dtype == torch.float64
    assert image.tolist() == [[3 + i / 2 for i in range(40)]]


def _read_tile(tmp_path: Path, content: bytes) -> torch.Tensor:
    path = tmp_path / "tile.fits"
    path.write_bytes(content)
    return torchfits.read(str(path), hdu=1)


@pytest.mark.parametrize("bzero", [0, 2**63])
def test_compressed_int64_image(tmp_path: Path, bzero: int) -> None:
    """zvalid-tiles: "illegal datatype code value"."""
    pixels = (np.arange(40) - 20 + 2**60).astype(">i8")
    content = _image_of_one_tile("COMPRESSED_DATA", 64, *_gzipped(pixels), BZERO=bzero)
    image = _read_tile(tmp_path, content)
    assert image.dtype == (torch.uint64 if bzero else torch.int64)
    assert image.tolist() == [[bzero + 2**60 + i - 20 for i in range(40)]]


@pytest.mark.parametrize("dtype", [">i1", ">i2", ">i4", ">i8", ">f4", ">f8"])
def test_nocompress_tile(tmp_path: Path, dtype: str) -> None:
    """zvalid-tiles: "error uncompressing image"."""
    data = _PIXELS[:40].astype(dtype).tobytes()
    bitpix = np.dtype(dtype).itemsize * (-8 if "f" in dtype else 8)
    content = _image_of_one_tile(
        "COMPRESSED_DATA", bitpix, len(data), data, ZCMPTYPE="'NOCOMPRESS'"
    )
    assert _read_tile(tmp_path, content).tolist() == [list(range(40))]


@pytest.mark.parametrize("compress", ["RICE_1", "GZIP_2", "HCOMPRESS_1"])
@pytest.mark.parametrize("shape", [(3, 2, 9, 10), (2, 3, 2, 9, 10)])
def test_compressed_image_of_many_dimensions(
    tmp_path: Path, compress: str, shape: tuple[int, ...]
) -> None:
    """zvalid-tiles: "only 1D, 2D, or 3D images are currently supported"."""
    path = tmp_path / "cube.fits"
    image = torch.arange(int(np.prod(shape)), dtype=torch.int32).reshape(shape)
    tile = (
        (*[1] * (len(shape) - 2), 5, 7) if compress != "GZIP_2" else (2,) * len(shape)
    )
    torchfits.write(path, image, compress=compress, tile_shape=tile)
    assert torch.equal(torchfits.read(path, hdu=1), image)


def test_compressed_image_of_six_dimensions_raises(tmp_path: Path) -> None:
    """zvalid-tiles: only the first pixel of each tile along the last axis was
    read or written."""
    path = tmp_path / "cube.fits"
    with pytest.raises(RuntimeError, match="illegal number of dimensions"):
        torchfits.write(path, torch.zeros(2, 2, 2, 2, 2, 3), compress="GZIP_1")
    axes = {f"ZNAXIS{i}": 2 for i in range(1, 6)} | {"ZNAXIS6": 3}
    tiles = {f"ZTILE{i}": 2 for i in range(1, 6)} | {"ZTILE6": 3}
    data = _gzipped(_PIXELS[:96])
    path.write_bytes(
        _image_of_one_tile("COMPRESSED_DATA", -32, *data, ZNAXIS=6, **axes, **tiles)
    )
    with pytest.raises(RuntimeError, match="illegal number of dimensions"):
        torchfits.read(path, hdu=1)


@pytest.mark.parametrize("compress", ["RICE_1", "HCOMPRESS_1", "PLIO_1"])
def test_integer_tiles_of_a_float_image(tmp_path: Path, compress: str) -> None:
    """zvalid-tiles: astropy writes these for ``quantize_level=0``. The integers
    were read as the bytes of float32 values."""
    path = tmp_path / "integers.fits"
    image = torch.arange(100, dtype=torch.int32).reshape(10, 10)
    torchfits.write(path, image, compress=compress)
    content = path.read_bytes()
    card = b"ZBITPIX =                   32"
    assert content.count(card) == 1
    read = _read_tile(tmp_path, content.replace(card, card.replace(b" 32", b"-32")))
    assert read.dtype == torch.float32
    assert torch.equal(read, image.float())


_ZEROS = np.array([-2147483646, 7] * 20, dtype=">i4")  # 0 in SUBTRACTIVE_DITHER_2


@pytest.mark.parametrize(
    ("column", "data", "keywords", "first", "second"),
    [
        # A tile that could not be quantized, next to others that were:
        ("GZIP_COMPRESSED_DATA", _PIXELS[:40], {"BSCALE": 2, "BZERO": 5}, 5, 7),
        ("GZIP_COMPRESSED_DATA", _PIXELS[:40].astype(">f8"), {"BSCALE": 2}, 0, 2),
        # One scale for all the tiles:
        (
            "COMPRESSED_DATA",
            _PIXELS[:40].astype(">i4"),
            {"ZSCALE": 0.5, "ZZERO": 3},
            3,
            3.5,
        ),
        # Pixels that are exactly 0 in the file:
        (
            "COMPRESSED_DATA",
            _ZEROS,
            {
                "ZSCALE": 1e-9,
                "ZZERO": 1,
                "ZQUANTIZ": "'SUBTRACTIVE_DITHER_2'",
                "ZDITHER0": 1,
                "BZERO": 5,
            },
            5,
            6,
        ),
    ],
    ids=["float32", "float64", "keywords", "zeros"],
)
def test_scale_of_compressed_float_tiles(
    tmp_path: Path,
    column: str,
    data: np.ndarray,
    keywords: dict,
    first: float,
    second: float,
) -> None:
    """zvalid-tiles: the scale was not applied to some of the pixels."""
    bitpix = -64 if data.itemsize == 8 else -32
    image = _read_tile(
        tmp_path, _image_of_one_tile(column, bitpix, *_gzipped(data), **keywords)
    )
    assert image[0, :2].tolist() == pytest.approx([first, second])


def test_scaled_plio_image(tmp_path: Path) -> None:
    """zvalid-tiles: 32768 was taken off, as for unsigned 16-bit integers."""
    path = tmp_path / "plio.fits"
    image = torch.arange(100, dtype=torch.uint8).reshape(10, 10)
    header = {"QSCALE": 2.0, "QZERO": 32768.0}
    torchfits.write(path, image, header=header, compress="PLIO_1")
    content = path.read_bytes()
    content = content.replace(b"QSCALE  ", b"BSCALE  ").replace(
        b"QZERO   ", b"BZERO   "
    )
    assert torch.equal(_read_tile(tmp_path, content), 2.0 * image + 32768)


@pytest.mark.parametrize(
    "content",
    [
        # Written past the buffer of the tile:
        _image_of_one_tile("UNCOMPRESSED_DATA", -32, 4000, _PIXELS.tobytes()),
        # The same, for a buffer of 2**62 pixels, or 2**64 bytes, or none:
        _image_of_one_tile(
            "UNCOMPRESSED_DATA", -32, 40, _PIXELS[:40].tobytes(), ZTILE1=2**62
        ),
        # Pixels that stayed as they were in the buffer:
        _image_of_one_tile("UNCOMPRESSED_DATA", -32, 10, _PIXELS[:10].tobytes()),
        # Read through a null pointer:
        _image_of_one_tile("GZIP_COMPRESSED_DATA", -64, *_gzipped(_PIXELS[:40])),
        _image_of_one_tile("GZIP_COMPRESSED_DATA", -32, *_gzipped(_PIXELS[:20])),
        # Pixels of a size that the conversion to the type of the image left out:
        _image_of_one_tile("COMPRESSED_DATA", 8, *_gzipped(_PIXELS[:80])),
        # Read past the end of the tile:
        _image_of_one_tile("COMPRESSED_DATA", -32, *_gzipped(_PIXELS[:20])),
    ],
    ids=[
        "long",
        "huge",
        "short",
        "float32 as float64",
        "half",
        "int64 as uint8",
        "int16 as float32",
    ],
)
def test_tile_of_another_size_raises(tmp_path: Path, content: bytes) -> None:
    """ztile-size: imcomp_decompress_tile took the size of the pixels that a tile
    holds for the size of the tile."""
    path = tmp_path / "tile.fits"
    path.write_bytes(content)
    _assert_read_raises(str(path), hdu=1)


def test_gzip_tile_that_does_not_inflate_raises(tmp_path: Path) -> None:
    """ztile-size: it was taken to have the size of the tile before it, here twice
    that of the buffer, and the bytes after the buffer were swapped."""
    path = tmp_path / "tile.fits"
    side = 100_000
    good = gzip.compress(bytes(4 * side))
    bad = good[:20] + b"\xff" * 20
    second_row = struct.pack(">4i", 0, 0, len(bad), len(good))
    path.write_bytes(
        _image_of_one_tile(
            "COMPRESSED_DATA",
            16,
            len(good),
            second_row + good + bad,
            NAXIS2=2,
            PCOUNT=len(good + bad),
            ZNAXIS1=side,
            ZNAXIS2=2,
            ZTILE1=side,
        )
    )
    _assert_read_raises(str(path), hdu=1)


_PEAK_MEMORY = """
import resource, sys
import torch  # some 200 MB, which the first read would load
import torchfits
def peak():  # in MB
    unit = 2**20 if sys.platform == "darwin" else 2**10
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // unit
before = peak()
try:
    torchfits.read(sys.argv[1], hdu=1)
except RuntimeError:
    print(peak() - before)
"""


def test_tile_longer_than_the_file_allocates_nothing(tmp_path: Path) -> None:
    """ztile-size: a damaged descriptor made the read fill up to 4 GB."""
    path = tmp_path / "tile.fits"
    path.write_bytes(
        _image_of_one_tile(
            "COMPRESSED_DATA",
            16,
            2**31 - 1,
            bytes(100),
            TFORM2="'1PI(100)'",
            ZCMPTYPE="'PLIO_1  '",
        )
    )
    assert int(_run_child(_PEAK_MEMORY, str(path))) < 100


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
@pytest.mark.parametrize("algorithm", ["HCOMPRESS_1", "PLIO_1"])
def test_tile_that_leaves_pixels_out_raises(
    tmp_path: Path, dtype: torch.dtype, algorithm: str
) -> None:
    """ztile-size: the read returned the memory of the process where the tile has
    no pixels."""
    path = tmp_path / "tile.fits"
    noise = torch.randint(0, 200, (4, 200), dtype=dtype)
    torchfits.write(path, noise, compress=algorithm, tile_shape=(4, 200))
    _, length, tile, _ = _compressed_tile(path)
    if algorithm == "HCOMPRESS_1":  # 4 x 20 pixels, all 0
        header = struct.pack(">2s3iq3B", b"\xdd\x99", 4, 20, 0, 0, 0, 0, 0)
    else:  # no line list
        header = struct.pack(">7h", 0, 7, 0, 0, 0, 0, 0)
    buf = bytearray(path.read_bytes())
    buf[tile : tile + len(header) + 20] = header + bytes(20)
    path.write_bytes(bytes(buf))
    _assert_read_raises(str(path), hdu=1)


@pytest.mark.parametrize("algorithm", ["GZIP_1", "GZIP_2"])
def test_truncated_gzip_tile_raises(tmp_path: Path, algorithm: str) -> None:
    """zcompress-truncated-input: uncompress2mem_from_mem grew its output
    buffer forever once a truncated tile ran out of input (the read hung)."""
    path = _write_compressed(tmp_path / "gzip.fits", torch.int32, algorithm)
    _truncate_tile(path)
    _assert_read_raises(str(path), hdu=1)


_EXPECT_NUM_HDUS_ERROR = """
import sys
import torchfits
try:
    n = torchfits.read_num_hdus(sys.argv[1])
except (RuntimeError, OSError, ValueError) as exc:
    print("RAISED", type(exc).__name__, exc)
else:
    print("COUNTED", n)
"""


@pytest.mark.parametrize(("znaxis1", "ztile1"), [(0, 1), (-5, 1), (48, -16)])
def test_compressed_image_without_tiles_raises(
    tmp_path: Path, znaxis1: int, ztile1: int
) -> None:
    """znaxis-zero-tiles: ZNAXIS1 = 0 with ZTILE1 = 1 made the tile count 0 and
    imcomp_get_compressed_image_par divided LONG_MAX by it (SIGFPE) as soon as
    the HDU was opened -- even counting HDUs crashed (found by the fuzz lane)."""
    path = _write_compressed(tmp_path / "ztiles.fits", torch.int16, "RICE_1")
    buf = bytearray(path.read_bytes())
    for key, value in (("ZNAXIS1", znaxis1), ("ZTILE1", ztile1)):
        at = buf.index(f"{key:<8}=".encode())
        buf[at : at + 80] = _card(key, value).ljust(80)
    path.write_bytes(bytes(buf))
    out = _run_child(_EXPECT_NUM_HDUS_ERROR, str(path))
    assert out.startswith("RAISED"), out
    _assert_read_raises(str(path), hdu=1)


def test_intact_compressed_tiles_still_read(tmp_path: Path) -> None:
    """The decoder checks must not reject valid tiles."""
    for algorithm in ("RICE_1", "HCOMPRESS_1", "GZIP_1", "GZIP_2"):
        for dtype in (torch.int16, torch.int32):
            path = _write_compressed(
                tmp_path / f"{algorithm}-{dtype}.fits", dtype, algorithm
            )
            expected = (torch.arange(64 * 64) % 97 * 3).reshape(64, 64).to(dtype)
            assert torch.equal(torchfits.read(str(path), hdu=1), expected)


# --------------------------------------------------------------------------
# Images with many axes


def _write_many_axis_image(path: Path, naxis: int) -> Path:
    cards = [_card("SIMPLE", True), _card("BITPIX", 16), _card("NAXIS", naxis)]
    cards += [_card(f"NAXIS{i}", 1) for i in range(1, naxis + 1)]
    path.write_bytes(_header(cards) + _pad(b"\0\1"))
    return path


def test_image_section_of_many_axis_image_raises(tmp_path: Path) -> None:
    """copy-image-section-naxis: fits_copy_image_section (extended syntax
    "[a:b,c:d]") read all NAXISn into a 9-element stack array before
    rejecting NAXIS > 4."""
    path = _write_many_axis_image(tmp_path / "axes60.fits", 60)
    out = _assert_read_raises(f"{path}[1:1,1:1]")
    assert "dimensions" in out


@pytest.mark.parametrize("naxis", [100, 999])
def test_image_with_more_axes_than_cfitsio_caches_raises(
    tmp_path: Path, naxis: int
) -> None:
    """image-naxis-cache: ffpinit cached every NAXISn in
    FITSfile.imgnaxis[99]."""
    path = _write_many_axis_image(tmp_path / f"axes{naxis}.fits", naxis)
    out = _assert_read_raises(str(path))
    assert "NAXIS > 99" in out


def test_ten_axis_image_reads_raise(tmp_path: Path) -> None:
    """getcol-ndim: fits_read_subset/fits_read_pix walked NAXIS > 9 past a
    naxes[9] array; torchfits also refuses such images before calling them."""
    path = _write_many_axis_image(tmp_path / "axes10.fits", 10)
    with pytest.raises(RuntimeError, match="at most 9 axes"):
        torchfits.read(str(path))
    with pytest.raises(RuntimeError):
        torchfits.read_subset(str(path), 0, 0, 0, 1, 1)


# --------------------------------------------------------------------------
# Tables


@pytest.mark.parametrize(
    ("xtension", "naxis1", "naxis2"),
    [("BINTABLE", 8, "-1J"), ("BINTABLE", "x", 4), ("TABLE", 8, "abc")],
)
def test_table_with_a_non_integer_naxis_raises(
    tmp_path: Path, xtension: str, naxis1: object, naxis2: object
) -> None:
    """getkey-naxes-status: ffgttb returned `*status == BAD_NAXES` (0) for a
    NAXIS1/NAXIS2 that is not an integer, so ffbinit/ffainit went on with
    TFIELDS, PCOUNT and NAXIS2 never read and calloc'd column descriptors
    for an uninitialised TFIELDS -- petabyte requests (AddressSanitizer
    aborts on them in the sanitizer workflow) or gigabytes it then
    initialised. Found by the fuzz lane under ASan."""
    cards = [
        _card("XTENSION", xtension),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", naxis1),
        _card("NAXIS2", naxis2),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", 2),
        _card("TFORM1", "J" if xtension == "BINTABLE" else "I4"),
        _card("TFORM2", "J" if xtension == "BINTABLE" else "I4"),
    ]
    if xtension == "TABLE":
        cards += [_card("TBCOL1", 1), _card("TBCOL2", 5)]
    path = tmp_path / "naxes.fits"
    path.write_bytes(_PRIMARY_NULL + _header(cards) + _pad(b"\0" * 64))
    out = _run_child(_EXPECT_NUM_HDUS_ERROR, str(path))
    assert out.startswith(("RAISED", "COUNTED")), out
    _assert_read_raises(str(path), hdu=1)


def test_ascii_table_with_too_many_fields_raises(tmp_path: Path) -> None:
    """getkey-tfields: ffgttb compared instead of assigning BAD_TFIELDS, so
    TFIELDS > 999 opened as a valid ASCII table."""
    fields = 1000
    cards = [
        _card("XTENSION", "TABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", fields),
        _card("NAXIS2", 1),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", fields),
    ]
    for i in range(1, fields + 1):
        cards += [_card(f"TBCOL{i}", i), _card(f"TFORM{i}", "A1")]
    path = tmp_path / "tfields.fits"
    path.write_bytes(_PRIMARY_NULL + _header(cards) + _pad(b"x" * fields, b" "))
    with pytest.raises((RuntimeError, OSError)):
        torchfits.table.read(str(path), hdu=1)


@pytest.mark.parametrize("mmap", [True, False])
def test_ascii_string_column_ignores_narrower_tdisp(tmp_path: Path, mmap: bool) -> None:
    """getcols-fixed-string-width: upstream 113781d cuts ffgcls2 strings to the
    TDISPn width; the vendored patch keeps whole fields (a display hint must
    not truncate data)."""
    cards = [
        _card("XTENSION", "TABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", 14),
        _card("NAXIS2", 2),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", 2),
        _card("TTYPE1", "NAME"),
        _card("TBCOL1", 1),
        _card("TFORM1", "A10"),
        _card("TDISP1", "A5"),
        _card("TTYPE2", "N"),
        _card("TBCOL2", 11),
        _card("TFORM2", "I4"),
    ]
    path = tmp_path / "tdisp.fits"
    rows = b"abcdefghij   1" + b"klmnopqrst   2"
    path.write_bytes(_PRIMARY_NULL + _header(cards) + _pad(rows, b" "))
    table = torchfits.table.read(str(path), hdu=1, mmap=mmap)
    assert table.column("NAME").to_pylist() == ["abcdefghij", "klmnopqrst"]
    tensors = torchfits.table.read_torch(str(path), hdu=1, mmap=mmap)
    assert bytes(tensors["NAME"][1].tolist()) == b"klmnopqrst"


def test_vla_string_descriptor_past_heap_raises(tmp_path: Path) -> None:
    """getcols-vla-strings: a 1PA string whose descriptor points past the
    heap. torchfits reads it as bytes through its own descriptor checks, not
    through the ffgcls2 path the patch hardens."""
    heap = b"abcdefgh"
    cards = [
        _card("XTENSION", "BINTABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", 8),
        _card("NAXIS2", 2),
        _card("PCOUNT", len(heap)),
        _card("GCOUNT", 1),
        _card("TFIELDS", 1),
        _card("TTYPE1", "S"),
        _card("TFORM1", "1PA(8)"),
    ]
    rows = struct.pack(">ii", 3, 0) + struct.pack(">ii", 5, 4096)
    path = tmp_path / "vla-string.fits"
    path.write_bytes(_PRIMARY_NULL + _header(cards) + _pad(rows + heap))
    script = """
    import sys
    import torchfits
    for kwargs in ({}, {"mmap": False}):
        try:
            torchfits.table.read(sys.argv[1], hdu=1, **kwargs)
        except (RuntimeError, OSError, ValueError) as exc:
            print("RAISED", type(exc).__name__, exc)
        else:
            print("READ")
    """
    out = _run_child(script, str(path))
    assert out.count("RAISED") == 2, out


# --------------------------------------------------------------------------
# IRAF .imh/.pix (CFITSIO converts them when the name ends in ".imh" and
# goes through the extended filename syntax, e.g. "x.imh[0]")


def _write_iraf(
    directory: Path,
    name: str,
    shape: tuple[int, ...] = (3, 4),
    physical: tuple[int, ...] | None = None,
    pixoff: int = 513,
    user: bytes = b"",
) -> str:
    """An IRAF v2 image (big-endian TY_SHORT); returns the .imh file name."""
    physical = physical or shape
    header = bytearray(2046)
    header[0:5] = b"imhv2"
    struct.pack_into(">i", header, 10, 3)  # pixel type TY_SHORT
    struct.pack_into(">i", header, 14, 0)  # pixels not byte-swapped
    struct.pack_into(">i", header, 18, len(shape))
    for i, n in enumerate(shape):
        struct.pack_into(">i", header, 22 + 4 * i, n)
    for i, n in enumerate(physical):
        struct.pack_into(">i", header, 50 + 4 * i, n)
    struct.pack_into(">i", header, 86, pixoff)  # in 2-byte units, 1-based
    pix = f"{name}.pix".encode()
    header[126 : 126 + len(pix)] = pix
    (directory / f"{name}.imh").write_bytes(bytes(header) + user + b"\0")
    pixels = np.arange(int(np.prod(physical)), dtype=">i2").tobytes()
    (directory / f"{name}.pix").write_bytes(b"impv2".ljust(1024, b"\0") + pixels)
    return f"{name}.imh"


_EXPECT_IRAF_IMAGE = """
import sys
import torchfits
image = torchfits.read(sys.argv[1] + "[0]")
print(tuple(image.shape), image.flatten().tolist())
"""


def _assert_iraf_reads(directory: Path, imh: str) -> None:
    out = _run_child(_EXPECT_IRAF_IMAGE, imh, cwd=directory)
    assert out.strip() == f"(4, 3) {list(range(12))}", out


def test_iraf_image_reads_through_extended_syntax(tmp_path: Path) -> None:
    """iraffits-bounds: the converter is reachable and still works."""
    _assert_iraf_reads(tmp_path, _write_iraf(tmp_path, "plain"))


def test_iraf_long_path_reads(tmp_path: Path) -> None:
    """iraffits-header-limits: IMHFILE/PIXFILE values of 66+ characters made
    hputcom() strncpy with a negative length."""
    name = "n" * 62  # "<name>.imh" is 66 characters
    imh = _write_iraf(tmp_path, name)
    assert len(imh) == 66
    _assert_iraf_reads(tmp_path, imh)


@pytest.mark.parametrize(
    "user",
    [
        pytest.param(
            b"".join(f"KEY{i:05d}= {i}\n".encode() for i in range(1000)), id="cards"
        ),
        pytest.param(b"\n" * 2_000_000, id="newlines"),
    ],
)
def test_iraf_header_with_many_lines_reads(tmp_path: Path, user: bytes) -> None:
    """iraffits-bounds: more user-area lines than the converted header was
    sized for overflowed it; iraffits-header-limits: past 720 cards
    ksearch() lost the END card (NULL + 80)."""
    _assert_iraf_reads(tmp_path, _write_iraf(tmp_path, "long", user=user))


@pytest.mark.parametrize(
    "geometry",
    [
        pytest.param({"pixoff": 1}, id="pixel-offset-inside-magic"),
        pytest.param({"shape": (2, 4, 0), "physical": (3, 4, 1)}, id="zero-axis"),
        pytest.param(
            {"shape": (65536, 32768), "physical": (65537, 2)}, id="size-overflow"
        ),
    ],
)
def test_iraf_bad_geometry_raises(tmp_path: Path, geometry: dict) -> None:
    """iraffits-bounds: pixel offset, zero axis and size overflow checks."""
    imh = _write_iraf(tmp_path, "bad", **geometry)
    _assert_read_raises(imh + "[0]", cwd=tmp_path)


# --------------------------------------------------------------------------
# drvrfile-outfile-tls

_OUTFILE_RACE = textwrap.dedent(
    """
    import os, sys, threading
    import numpy as np
    import torchfits
    import torchfits._C as c

    d, n = sys.argv[1], int(sys.argv[2])
    a = os.path.join(d, "a.fits")
    b = os.path.join(d, "b.fits")
    torchfits.write(a, np.full((4, 4), 1, np.int16), overwrite=True)
    torchfits.write(b, np.full((4, 4), 2, np.int16), overwrite=True)
    want = open(a, "rb").read()
    stop = False

    def plain_opens():
        while not stop:
            c.open_fits_file(b, "r").close()

    threads = [threading.Thread(target=plain_opens) for _ in range(3)]
    for t in threads:
        t.start()
    bad = []
    try:
        for k in range(n):
            out = os.path.join(d, f"out{k % 4}.fits")
            if os.path.exists(out):
                os.remove(out)
            try:
                c.open_fits_file(f"{a}({out})[0]", "r").close()
            except Exception as exc:  # noqa: BLE001
                bad.append(repr(exc))
                continue
            if not os.path.exists(out) or open(out, "rb").read() != want:
                bad.append(f"iteration {k}: {out} is not a copy of a.fits")
    finally:
        stop = True
        for t in threads:
            t.join()
    print("bad", len(bad), bad[:3])
    """
)


def test_outfile_copy_request_is_not_consumed_by_another_thread(
    tmp_path: Path,
) -> None:
    """drvrfile-outfile-tls: ``in.fits(out.fits)`` passed the output name
    from file_checkfile() (outside CFITSIO's lock) to file_open() (inside it)
    through one static buffer. torchfits opens files without the GIL, so a
    plain open on another thread could consume the request: out.fits got a
    copy of the wrong file, or none at all. The interleaving cannot be forced
    from Python; this stress loop hit it in about 6% of iterations on a
    4-core host before the fix (and never after)."""
    proc = subprocess.run(
        [sys.executable, "-c", _OUTFILE_RACE, str(tmp_path), "2000"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.startswith("bad 0 "), proc.stdout


# --------------------------------------------------------------------------
# cfitsio-4.8.0-flush-write-error.patch: a write that fails at the stdio
# flush (here EFBIG from RLIMIT_FSIZE) used to be dropped by ffflsh(), so
# closing the file reported success with its last block never written.

_FLUSH_FAILURE = """
import atexit, os, resource, signal, sys
import numpy as np
import torchfits.table as T

path = sys.argv[1]
limit = os.path.getsize(path) + 100
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, resource.RLIM_INFINITY))
# Lift the limit again before exit: a coverage build dumps its .gcda
# files then, and a file cut short at the limit corrupts them.
atexit.register(
    resource.setrlimit,
    resource.RLIMIT_FSIZE,
    (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
)
try:
    T.append_rows(path, {"ID": np.arange(1)})  # one block, below stdio's buffer
except RuntimeError as exc:
    print("raised:", exc)
    sys.exit(0)
print("append reported success")
sys.exit(3)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_FSIZE")
def test_write_error_at_flush_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "full.fits"
    torchfits.table.write(str(path), {"ID": np.arange(360, dtype=np.int64)})
    result = subprocess.run(
        [sys.executable, "-c", _FLUSH_FAILURE, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Failed to close" in result.stdout


def test_float_image_with_the_default_dither_seed(tmp_path: Path) -> None:
    """zdither0-range: stock CFITSIO 4.8.0 refuses the ZDITHER0 = 0 it writes
    itself until the first tile is compressed."""
    path = tmp_path / "f.fits"
    image = torch.arange(4096.0).reshape(64, 64) / 7 + torch.randn(64, 64)
    torchfits.write(path, image, compress="rice", quantize_level=16)
    assert 1 <= torchfits.read_header(path, 1, decompress=False)["ZDITHER0"] <= 10000
    assert (torchfits.read(path, hdu=1) - image).abs().max() < 0.1


@pytest.mark.parametrize(
    ("stored", "equivalent"),
    [(2147483647, 3647), (-5, 9995)],
    ids=["int32-max", "negative"],
)
def test_any_zdither0_decodes_inside_the_dither_table(tmp_path, stored, equivalent):
    """zdither0-range: a tile's dither offsets start at table index (tile + ZDITHER0 - 2) mod
    10000. CFITSIO summed the tile and ZDITHER0 in int: ZDITHER0 = 2**31 - 1
    (a fuzzed file) overflowed to a negative index and read before the table
    (a segfault about one read in twenty), as did a negative ZDITHER0. Any
    value now decodes exactly as the in-range seed with the same index."""
    rng = np.random.default_rng(3)
    image = torch.from_numpy(rng.normal(size=(64, 80)).astype(np.float32))
    ref = tmp_path / "ref.fits"
    torchfits.write(
        str(ref), image, compress="GZIP_2", quantize_level=4, dither_seed=equivalent
    )
    raw = bytearray(ref.read_bytes())
    at = raw.index(b"ZDITHER0= ")
    raw[at + 10 : at + 30] = f"{stored:>20d}".encode()
    hostile = tmp_path / "hostile.fits"
    hostile.write_bytes(bytes(raw))
    assert torchfits.read_header(str(hostile), 1)["ZDITHER0"] == stored
    for _ in range(20):  # the overflow crashed intermittently
        assert torch.equal(
            torchfits.read(str(hostile), hdu=1), torchfits.read(str(ref), hdu=1)
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("value", [float("nan"), 1e30])
def test_absolute_quantization_handles_empty_and_extreme_tiles(tmp_path, dtype, value):
    """quantize-tile-extrema keeps null extrema and integer casts in range."""
    image = torch.full((12, 16), value, dtype=dtype)
    path = tmp_path / "absolute.fits"
    torchfits.write(path, image, compress="RICE_1", quantize_level=-0.5, dither_seed=9)
    restored = torchfits.read(path, hdu=1)
    assert restored.dtype == image.dtype
    assert torch.allclose(restored, image, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("quantize_level", [-1.0, 4.0])
def test_quantized_tile_with_few_good_pixels_keeps_them(
    tmp_path, dtype, quantize_level
):
    """quantize-tile-ngood: a 5-pixel tile with 3 good pixels keeps all 3.

    FnNoise3 used to report no good pixels for such a row, so the tile was
    quantized from dummy extrema and finite pixels read back as NaN.
    """
    nan = float("nan")
    image = torch.tensor(
        [
            [-10.8096, nan, -9.4954, nan, nan],
            [-9.5455, -8.5650, nan, nan, -13.6726],
            [13.1786, nan, nan, -9.8938, -1.9341],
            [nan, 2.0, nan, nan, nan],
        ],
        dtype=dtype,
    )
    path = tmp_path / "few.fits"
    torchfits.write(
        path,
        image,
        compress="GZIP_1",
        quantize_level=quantize_level,
        tile_shape=(1, 5),
    )
    restored = torchfits.read(path, hdu=1)
    assert torch.equal(torch.isnan(restored), torch.isnan(image))
    finite = ~torch.isnan(image)
    assert torch.allclose(restored[finite], image[finite], rtol=0, atol=1.0)
