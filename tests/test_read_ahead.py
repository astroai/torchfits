"""Read-ahead windows for read-only files on big-block file systems.

CFITSIO reads disk files through stdio, whose buffer glibc caps at 8 KiB, so
a tile-compressed image costs about one read() per tile. Read-only handles
on a file system that prefers larger I/O (st_blksize above 8 KiB: Lustre and
CephFS report 4 MiB) read with pread() through read-ahead windows instead
(extern/patches/cfitsio-4.8.0-readonly-read-ahead.patch). Local file systems
get small ones, so these tests force the size with ``set_read_block_bytes``:
every byte must come back the same, in far fewer read calls, and no more
bytes than stdio reads.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

import torchfits
from torchfits import _core

POOL_THREADS = _core.thread_count()


@pytest.fixture
def read_block():
    """Set the read-block policy for files opened in the test; restore it after."""
    previous = _core.read_block_bytes()
    min_pixels = _core.tile_parallel_min_pixels()
    limit = _core.thread_limit()

    def set_policy(nbytes: int) -> None:
        torchfits.clear_file_cache()
        _core.set_read_block_bytes(nbytes)

    try:
        yield set_policy
    finally:
        _core.set_read_block_bytes(previous)
        _core.set_tile_parallel_min_pixels(min_pixels)
        _core.set_thread_limit(limit)
        torchfits.clear_file_cache()


def _bits(t: torch.Tensor) -> torch.Tensor:
    """Bit pattern view, so NaN payloads, -0.0 and Inf compare exactly."""
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype == torch.float64:
        return t.view(torch.int64)
    return t


@pytest.fixture(scope="module")
def mef(tmp_path_factory):
    """Three tile-compressed planes (float RICE, int GZIP, float GZIP_2) with
    one tile per row, plus an uncompressed image and a table: the layout of a
    survey coadd."""
    rng = np.random.default_rng(7)
    n = 512
    yy, xx = np.mgrid[0:n, 0:n]
    image = (
        np.sin(xx / 17.0) * np.cos(yy / 23.0) * 100 + rng.normal(0, 3, (n, n))
    ).astype(np.float32)
    image[5, 7] = np.nan
    mask = (rng.random((n, n)) < 0.05).astype(np.int32) * 16
    var = (image.astype(np.float64) ** 2 / 1e3 + 1).astype(np.float32)
    path = tmp_path_factory.mktemp("read_ahead") / "coadd.fits"
    p = str(path)
    torchfits.write(p, torch.from_numpy(image), compress="RICE_1", tile_shape=(1, n))
    torchfits.insert_hdu(
        p, torch.from_numpy(mask), index=2, compress="GZIP_1", tile_shape=(1, n)
    )
    torchfits.insert_hdu(
        p, torch.from_numpy(var), index=3, compress="GZIP_2", tile_shape=(1, n)
    )
    torchfits.insert_hdu(p, torch.from_numpy(image), index=4)
    table = {"ID": np.arange(3000, dtype=np.int64), "FLUX": rng.normal(size=3000)}
    torchfits.insert_hdu(p, table, index=5)
    assert torchfits.read_num_hdus(p) == 6
    return p


def _read_all(path: str) -> list:
    out = [torchfits.read(path, hdu=h) for h in (1, 2, 3, 4)]
    out.append(torchfits.read_hdus(path, [1, 2, 3]))
    out.append(torchfits.read_subset(path, 1, 100, 50, 228, 178))
    out.append(torchfits.read_header(path, 3))
    out.append(torchfits.table.read(path, hdu=5))
    return out


def _same(a, b) -> None:
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(_bits(a), _bits(b))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _same(a[k], b[k])
    elif hasattr(a, "column_names"):  # arrow table
        assert a.equals(b)
    else:
        assert a == b


def test_policy_round_trips_and_returns_the_previous_one(read_block):
    read_block(0)
    assert _core.read_block_bytes() == 0
    assert _core.set_read_block_bytes(65536) == 0
    assert _core.read_block_bytes() == 65536
    assert _core.set_read_block_bytes(-1) == 65536
    assert _core.read_block_bytes() == -1


@pytest.mark.parametrize("block", [512, 4096, 65536, 1 << 20, 4 << 20])
@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_every_byte_matches_stdio(mef, read_block, block, parallel):
    if parallel and POOL_THREADS < 2:
        pytest.skip("needs a native pool of >= 2 threads")
    _core.set_tile_parallel_min_pixels(1 if parallel else 1 << 62)
    read_block(-1)
    expected = _read_all(mef)
    read_block(block)
    _same(_read_all(mef), expected)


@pytest.mark.skipif(not os.path.exists("/proc/self/io"), reason="needs /proc/self/io")
def test_a_compressed_plane_takes_far_fewer_read_calls(tmp_path, read_block):
    """256 one-row GZIP tiles of about 7 KiB: about two read() calls per tile
    through a 4 KiB stdio buffer, a handful through the windows."""
    noise = torch.from_numpy(
        np.random.default_rng(3).normal(size=(256, 2048)).astype(np.float32)
    )
    path = str(tmp_path / "noise.fits")
    torchfits.write(path, noise, compress="GZIP_1", tile_shape=(1, 2048))
    _core.set_tile_parallel_min_pixels(1 << 62)

    def read_calls() -> int:
        torchfits.clear_file_cache()
        with open("/proc/self/io") as f:
            before = int(
                next(line for line in f if line.startswith("syscr")).split()[1]
            )
        out = torchfits.read(path, hdu=1)
        with open("/proc/self/io") as f:
            after = int(next(line for line in f if line.startswith("syscr")).split()[1])
        assert torch.equal(out, noise)
        return after - before

    read_block(-1)
    stdio = read_calls()
    read_block(1 << 20)
    windows = read_calls()
    assert stdio > 256, stdio
    assert windows * 10 < stdio, (stdio, windows)


_BYTES_READ = r"""
import sys
import torchfits
from torchfits import _core

path, block, parallel = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
_core.set_tile_parallel_min_pixels(1 if parallel else 1 << 62)
torchfits.read(path, hdu=1)  # imports and the pool, outside the count
torchfits.clear_file_cache()
_core.set_read_block_bytes(block)


def rchar():
    with open("/proc/self/io") as f:
        return int(next(line for line in f if line.startswith("rchar")).split()[1])


before = rchar()
torchfits.read(path, hdu=1)
print(rchar() - before)
"""


@pytest.mark.skipif(not os.path.exists("/proc/self/io"), reason="needs /proc/self/io")
@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_windows_read_no_more_bytes_than_stdio(tmp_path, parallel):
    """A thread's windows stop at the end of its band of tiles, and every
    window at the end of the HDU's data. Without those ranges, eight threads
    with 1 MiB windows read 1.9x the bytes stdio reads (each band's last
    window ran on into the next band, which another handle decodes), and one
    thread 1.07x (into the next HDU)."""
    noise = torch.from_numpy(
        np.random.default_rng(3).normal(size=(1024, 2048)).astype(np.float32)
    )
    path = str(tmp_path / "noise.fits")
    torchfits.write(path, noise, compress="GZIP_1", tile_shape=(1, 2048))
    torchfits.insert_hdu(path, noise, index=2)  # bytes to read on into
    env = dict(os.environ, TORCHFITS_NUM_THREADS="8", PYTHONNOUSERSITE="1")
    env.pop("TORCHFITS_READ_BLOCK", None)

    def bytes_read(block: int) -> int:
        out = subprocess.run(
            [sys.executable, "-c", _BYTES_READ, path, str(block), str(int(parallel))],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return int(out.stdout)

    stdio = bytes_read(-1)
    windows = bytes_read(1 << 20)
    assert stdio > 7_000_000, stdio
    assert windows <= stdio * 1.02, (stdio, windows)


@pytest.mark.parametrize("block", [-1, 4096, 1 << 20])
def test_a_truncated_file_fails_the_same_way(mef, tmp_path, read_block, block):
    """Cut inside the third plane's heap: past the end of the file a window
    read comes up short exactly where stdio's fread did."""
    data = open(mef, "rb").read()
    tail = 512 * 512 * 4 + 3000 * 16 + 4 * 2880  # plane 4, the table, headers
    cut = tmp_path / "cut.fits"
    cut.write_bytes(data[: len(data) - tail - 100_000])
    read_block(-1)
    with pytest.raises(Exception) as stdio:
        torchfits.read(str(cut), hdu=3)
    read_block(block)
    with pytest.raises(Exception) as windows:
        torchfits.read(str(cut), hdu=3)
    assert type(windows.value) is type(stdio.value)
    assert str(windows.value) == str(stdio.value)


@pytest.mark.parametrize(
    ("value", "policy"),
    [("off", -1), ("0", -1), ("65536", 65536), ("auto", 0), ("big", 0), ("-1", 0)],
)
def test_the_environment_sets_the_policy_at_import(value, policy):
    env = dict(os.environ, TORCHFITS_READ_BLOCK=value, PYTHONNOUSERSITE="1")
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torchfits._core as c; print(c.read_block_bytes())",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(out.stdout.strip()) == policy
