"""Regression tests for the write fast paths (plan PF-9 / PF-12).

Each fast path must produce exactly the bytes and semantics of the path it
replaces; these tests pin that, plus the mechanism (so a refactor that
silently drops back to the slow path is caught).
"""

from __future__ import annotations

import errno
import os
import stat
import sys

import numpy as np
import pytest
import torch

import torchfits
import torchfits._C as C
from torchfits._io_engine import _file_ops

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="renameat2 is Linux-only"
)


@linux_only
def test_overwrite_publishes_with_exchange_not_rename(tmp_path, monkeypatch):
    """An overwrite swaps the names instead of renaming over the target.

    rename() over an existing file makes ext4/btrfs start writeback of the
    new file (2-3x the cost of the write itself); the swap does not.
    """
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(4, 4), overwrite=True)
    os.chmod(path, 0o640)
    inode_before = os.stat(path).st_ino

    def no_replace(*args, **kwargs):
        raise AssertionError("os.replace used for an overwrite")

    monkeypatch.setattr(_file_ops.os, "replace", no_replace)
    torchfits.write(str(path), torch.ones(4, 4), overwrite=True)
    monkeypatch.undo()

    assert os.stat(path).st_ino != inode_before
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o640
    assert torch.equal(torchfits.read(str(path)), torch.ones(4, 4))
    assert sorted(os.listdir(tmp_path)) == ["img.fits"], "old file left behind"


def test_overwrite_falls_back_to_replace_without_exchange(tmp_path, monkeypatch):
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(3), overwrite=True)
    monkeypatch.setattr(C, "exchange_paths", lambda a, b: errno.ENOSYS)
    torchfits.write(str(path), torch.full((3,), 7.0), overwrite=True)
    assert torch.equal(torchfits.read(str(path)), torch.full((3,), 7.0))
    assert sorted(os.listdir(tmp_path)) == ["img.fits"]


@linux_only
def test_exchange_paths_swaps_and_reports_errno(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"A")
    b.write_bytes(b"B")
    assert C.exchange_paths(str(a), str(b)) == 0
    assert (a.read_bytes(), b.read_bytes()) == (b"B", b"A")
    assert C.exchange_paths(str(a), str(tmp_path / "missing")) == errno.ENOENT
    assert np.array_equal(np.frombuffer(a.read_bytes(), np.uint8), [ord("B")])


_DTYPES = [
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.uint16,
    torch.int32,
    torch.uint32,
    torch.int64,
    torch.uint64,
    torch.float32,
    torch.float64,
]


def _ramp(n: int, dtype: torch.dtype) -> torch.Tensor:
    info = torch.iinfo(dtype) if not dtype.is_floating_point else None
    if info is None:
        return torch.linspace(-1e6, 1e6, n, dtype=torch.float64).to(dtype)
    # Cover both extremes (offset conventions flip the sign bit there).
    values = np.linspace(0.0, 1.0, n) * (float(info.max) - float(info.min))
    out = torch.from_numpy((values + float(info.min)).astype(np.float64)).to(dtype)
    out[0], out[-1] = info.min, info.max
    return out


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_raw_image_writer_round_trips_across_chunks(tmp_path, dtype):
    """The big-endian writer feeds CFITSIO ~1 MiB chunks: cross several,
    end mid-record, and keep every value (including the unsigned extremes)."""
    n = 300_007  # 2.4 MB of float64: three chunks plus a partial record
    data = _ramp(n, dtype)
    path = tmp_path / "ramp.fits"
    torchfits.write(str(path), data, overwrite=True)
    back = torchfits.read(str(path))
    assert back.dtype == dtype
    assert torch.equal(back, data)
    assert os.path.getsize(path) % 2880 == 0


def test_native_writer_stores_unsigned_without_a_signed_copy(tmp_path):
    """write_fits_file takes unsigned tensors itself (BZERO storage), so the
    Python layer no longer builds an int32 and an int16 copy of a uint16
    image; a payload without the cards gets them from the writer."""
    path = tmp_path / "u16.fits"
    data = torch.tensor([[0, 1, 32767, 32768, 65535]], dtype=torch.uint16)
    C.write_fits_file(str(path), [{"data": data}], False)
    assert torch.equal(torchfits.read(str(path)), data)
    header = torchfits.read_header(str(path))
    assert int(header["BZERO"]) == 32768 and float(header["BSCALE"]) == 1.0


def test_header_cards_and_checksums_are_written_in_one_handle(tmp_path, monkeypatch):
    """No second open per HDU for the card replay or the checksum stamp."""

    def reopened(*args, **kwargs):
        raise AssertionError("file reopened after the native write")

    monkeypatch.setattr(C, "write_hdu_header_cards", reopened)
    monkeypatch.setattr(C, "write_hdu_checksums", reopened)
    header = torchfits.Header({"OBJECT": "M31"})
    header.add_history("calibrated")
    header.add_comment("one comment")
    header["LONGSTR"] = "x" * 150
    image = torch.arange(64.0).reshape(8, 8)
    path = tmp_path / "img.fits"
    torchfits.write(str(path), image, header=header, checksum=True)
    hdul_path = tmp_path / "mef.fits"
    torchfits.write(
        str(hdul_path),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(image, header=header),
                torchfits.TableHDU({"x": torch.arange(5)}, header=header),
            ]
        ),
        checksum=True,
    )
    monkeypatch.undo()

    cards = torchfits.read_header(str(path))
    assert cards["OBJECT"] == "M31" and cards["LONGSTR"] == "x" * 150
    assert "calibrated" in str(cards.get("HISTORY"))
    keys = [str(card.key) for card in cards.cards]
    # Value cards first, then the commentary, then the checksum pair.
    assert keys.index("LONGSTR") < keys.index("HISTORY") < keys.index("CHECKSUM")
    assert keys[-2:] == ["CHECKSUM", "DATASUM"]
    assert torch.equal(torchfits.read(str(path)), image)
    for p, nhdu in ((path, 1), (hdul_path, 2)):
        for hdu in range(nhdu):
            assert torchfits.verify_checksums(str(p), hdu=hdu)["ok"]
    assert "calibrated" in str(torchfits.read_header(str(hdul_path), hdu=1))


def test_large_header_does_not_move_written_data(tmp_path):
    """Cards go in before the pixels: a header that needs several blocks is
    laid out like one written up front, and the data reads back intact."""
    header = {f"KEY{i:04d}": float(i) for i in range(200)}
    image = torch.rand(256, 256)
    path = tmp_path / "hdr.fits"
    torchfits.write(str(path), image, header=header, checksum=True)
    raw = path.read_bytes()
    end = raw.index(b"END" + b" " * 77)
    data_start = (end // 2880 + 1) * 2880
    assert len(raw) == data_start + ((image.numel() * 4 + 2879) // 2880) * 2880
    stored = np.frombuffer(raw[data_start : data_start + image.numel() * 4], ">f4")
    assert np.array_equal(stored.reshape(256, 256), image.numpy())
    assert torchfits.verify_checksums(str(path))["ok"]


def test_temp_name_is_not_precreated(tmp_path, monkeypatch):
    """The temp file is created once, by CFITSIO: no mkstemp create+unlink
    (an inode allocation per write, more than a small image's write)."""
    import tempfile

    def no_mkstemp(*args, **kwargs):
        raise AssertionError("mkstemp used for the write temp file")

    monkeypatch.setattr(tempfile, "mkstemp", no_mkstemp)
    path = tmp_path / "small.fits"
    torchfits.write(str(path), torch.ones(2, 2))
    torchfits.write(str(path), torch.zeros(2, 2), overwrite=True)
    temp = _file_ops._sibling_temp_path(str(path))
    assert os.path.dirname(temp) == str(tmp_path)
    assert os.path.basename(temp).startswith(".small.fits.")
    assert temp.endswith(".tmp.fits") and not os.path.lexists(temp)
    assert sorted(os.listdir(tmp_path)) == ["small.fits"]
