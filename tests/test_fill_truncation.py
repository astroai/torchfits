"""A file cut inside its last HDU's fill still holds every declared byte.

FITS pads each HDU to whole 2880-byte records, and that fill is not data.
A copy that stops inside the fill, or never wrote it, reads like the whole
file. A copy that stops inside the declared data raises TruncatedFITSError
on every read path. See GitHub #296.

Before 1.4.1, small and scaled images and cutouts failed with
``status=108``, because CFITSIO loads its I/O buffer a whole record at a
time (extern/patches/cfitsio-4.7.0-partial-final-record.patch).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import torchfits
from torchfits._errors import TruncatedFITSError
from torchfits._fits_structure import iter_fits_hdus
from torchfits.hdu import RandomGroups

BLOCK = 2880
BITPIX = {
    "uint8": 8,
    "int16": 16,
    "int32": 32,
    "int64": 64,
    "float32": -32,
    "float64": -64,
}


def _card(key: str, value: object) -> str:
    text = ("T" if value else "F") if isinstance(value, bool) else str(value)
    return f"{key:<8}= {text:>20}".ljust(80)


def _primary_image(arr: np.ndarray, *extra: tuple[str, object]) -> bytes:
    """A primary image HDU holding ``arr``, without the fill after its data."""
    cards = [
        _card("SIMPLE", True),
        _card("BITPIX", BITPIX[arr.dtype.name]),
        _card("NAXIS", arr.ndim),
    ]
    cards += [_card(f"NAXIS{i}", n) for i, n in enumerate(reversed(arr.shape), 1)]
    cards += [_card(key, value) for key, value in extra]
    header = "".join(cards).encode() + b"END".ljust(80)
    header += b" " * (-len(header) % BLOCK)
    return header + arr.astype(arr.dtype.newbyteorder(">")).tobytes()


def _data_end(path: Path) -> int:
    """Where the last HDU's declared data ends."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        last = list(iter_fits_hdus(handle, size))[-1]
    return last.data_start + last.data_size


def _cuts(path: Path) -> dict[str, str]:
    """Copies of ``path`` cut halfway into the fill, at the data end, and
    one byte inside the data."""
    raw = path.read_bytes()
    end = _data_end(path)
    assert end < len(raw), "the last HDU needs fill to cut"
    out = {}
    for name, size in (
        ("fill", (end + len(raw)) // 2),
        ("unfilled", end),
        ("data", end - 1),
    ):
        cut = path.with_name(f"{path.stem}-{name}.fits")
        cut.write_bytes(raw[:size])
        out[name] = str(cut)
    return out


def _same(got: Any, expected: Any) -> None:
    torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("fill", ["half", "none"])
@pytest.mark.parametrize("side", [3, 32, 100])
@pytest.mark.parametrize("dtype", list(BITPIX))
def test_image_cut_inside_its_fill_reads_whole(
    tmp_path: Path, dtype: str, side: int, fill: str
) -> None:
    arr = (np.arange(side * side) % 100).reshape(side, side).astype(dtype)
    raw = _primary_image(arr)
    pad = -len(raw) % BLOCK
    path = tmp_path / "cut.fits"
    path.write_bytes(raw + b"\0" * (pad // 2 if fill == "half" else 0))
    for mmap in (True, False):
        got = torchfits.read(str(path), hdu=0, mmap=mmap)
        np.testing.assert_array_equal(got.numpy(), arr)


@pytest.mark.parametrize("side", [3, 100])
@pytest.mark.parametrize("dtype", ["uint8", "int16", "float32", "float64"])
def test_image_cut_inside_its_data_is_truncated(
    tmp_path: Path, dtype: str, side: int
) -> None:
    arr = (np.arange(side * side) % 100).reshape(side, side).astype(dtype)
    path = tmp_path / "cut.fits"
    path.write_bytes(_primary_image(arr)[:-1])
    for mmap in (True, False):
        with pytest.raises(TruncatedFITSError):
            torchfits.read(str(path), hdu=0, mmap=mmap)


# 2881 one-byte pixels after a one-record header leave a single data byte in
# the last record, which CFITSIO's disk driver takes for an end-of-file mark
# when it is read on its own.
LONE_BYTE = (np.arange(2881) % 251).astype(np.uint8)
SCALED: dict[str, tuple[np.ndarray, tuple[str, object]]] = {
    "int16 BSCALE": (np.arange(64, dtype=np.int16).reshape(8, 8), ("BSCALE", 2.0)),
    "float32 BSCALE": (np.arange(64, dtype=np.float32).reshape(8, 8), ("BSCALE", 2.0)),
    "uint8 BSCALE, lone data byte": (LONE_BYTE, ("BSCALE", 2.0)),
    "uint8 BLANK, lone data byte": (LONE_BYTE, ("BLANK", 7)),
}


@pytest.mark.parametrize("case", list(SCALED))
def test_scaled_image_cut_inside_its_fill_reads_whole(
    tmp_path: Path, case: str
) -> None:
    arr, card = SCALED[case]
    raw = _primary_image(arr, card)
    whole = tmp_path / "whole.fits"
    whole.write_bytes(raw + b"\0" * (-len(raw) % BLOCK))
    cut = tmp_path / "cut.fits"
    cut.write_bytes(raw)
    for mmap in (True, False):
        _same(
            torchfits.read(str(cut), hdu=0, mmap=mmap),
            torchfits.read(str(whole), hdu=0, mmap=mmap),
        )


def test_lone_byte_short_of_the_data_is_truncated(tmp_path: Path) -> None:
    """The last record holds one byte of data, but the data needs two."""
    arr = (np.arange(2882) % 251).astype(np.uint8)
    path = tmp_path / "cut.fits"
    path.write_bytes(_primary_image(arr, ("BSCALE", 2.0))[:-1])
    assert path.stat().st_size % BLOCK == 1
    for mmap in (True, False):
        with pytest.raises(TruncatedFITSError):
            torchfits.read(str(path), hdu=0, mmap=mmap)


def test_cutout_of_image_cut_inside_its_fill(tmp_path: Path) -> None:
    small = np.arange(64, dtype=np.float32).reshape(8, 8)
    scaled = (np.arange(161 * 161) % 251).astype(np.uint8).reshape(161, 161)
    for name, raw, box in (
        ("small", _primary_image(small), (1, 1, 4, 4)),
        # 161 * 161 % 2880 == 1: a lone data byte in the last record
        ("scaled", _primary_image(scaled, ("BSCALE", 2.0)), (150, 150, 161, 161)),
    ):
        whole = tmp_path / f"{name}.fits"
        whole.write_bytes(raw + b"\0" * (-len(raw) % BLOCK))
        for cut_name, path in _cuts(whole).items():
            if cut_name == "data":
                with pytest.raises(TruncatedFITSError):
                    torchfits.read_subset(path, 0, *box)
            else:
                _same(
                    torchfits.read_subset(path, 0, *box),
                    torchfits.read_subset(str(whole), 0, *box),
                )


def test_random_groups_cut_inside_their_fill(tmp_path: Path) -> None:
    path = tmp_path / "groups.fits"
    groups = RandomGroups(
        torch.arange(12, dtype=torch.float32).reshape(3, 2, 2),
        torch.arange(3, dtype=torch.float32).reshape(3, 1),
        ("U",),
    )
    torchfits.write(str(path), groups, overwrite=True)
    expected = torchfits.read(str(path))
    cuts = _cuts(path)
    for name in ("fill", "unfilled"):
        got = torchfits.read(cuts[name])
        _same(got.data, expected.data)
        _same(got.par_array, expected.par_array)
    with pytest.raises(TruncatedFITSError):
        torchfits.read(cuts["data"])
