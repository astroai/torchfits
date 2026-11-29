"""Cached read metadata and cached reads belong to the file version they came from.

Defects let a read pair one file's metadata with another file's bytes:

* the native image readers (``read_full_nocache`` above all) trusted the
  shared per-path image metadata (BITPIX/NAXIS, compression, BSCALE/BZERO) for
  whatever file their handle opened, as long as the metadata generation had
  not rotated. A same-size in-place rewrite inside the 1 s validation window,
  or a replace a writer has published but not yet invalidated, returned the
  old shape and dtype filled with the new file's bytes. Those caches (and the
  EXTNAME index cache) are now used and published only by a handle whose
  descriptor reads exactly the version they describe;

Each scenario runs in a subprocess with a long validation window, so "inside
the window" does not depend on how fast the machine is.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

_ENV = dict(os.environ, TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS="600000")


def _run(body: str, *args: str) -> str:
    script = _PRELUDE + textwrap.dedent(body)
    proc = subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        timeout=120,
        env=_ENV,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


_PRELUDE = """
import os, sys, time
import torch, torchfits

def blob(path, hdus):
    torchfits.write(path, hdus, overwrite=True)
    with open(path, "rb") as fh:
        return fh.read()

def rewrite_in_place(path, data):
    # Let the timestamp tick: the version is (dev, ino, size, mtime, ctime).
    time.sleep(0.05)
    with open(path, "r+b") as fh:
        fh.write(data)
"""


@pytest.mark.parametrize("use_cache", [False, None])
@pytest.mark.parametrize("mmap", [True, False])
def test_same_size_inplace_rewrite_inside_window_is_read_as_new_file(
    tmp_path, use_cache, mmap
) -> None:
    script = """
    p, scratch, use_cache, mmap = sys.argv[1], sys.argv[2], eval(sys.argv[3]), eval(sys.argv[4])
    old = blob(scratch, torch.full((10, 10), 1, dtype=torch.int16))
    new = blob(scratch, torch.full((5, 20), 2.5, dtype=torch.float32))
    assert len(old) == len(new)
    with open(p, "wb") as fh:
        fh.write(old)
    for _ in range(3):
        torchfits.read(p, use_cache=use_cache, mmap=mmap)
    rewrite_in_place(p, new)
    for _ in range(2):
        got = torchfits.read(p, use_cache=use_cache, mmap=mmap)
        assert got.dtype == torch.float32 and tuple(got.shape) == (5, 20), (
            got.dtype, tuple(got.shape), got.flatten()[:3].tolist())
        assert torch.equal(got, torch.full((5, 20), 2.5)), got.flatten()[:3].tolist()
    # The native entry points directly, and a multi-HDU read.
    for fn in (torchfits._C.read_full_nocache, torchfits._C.read_full,
               torchfits._C.read_full_cached):
        got = fn(p, 0, mmap)
        assert got.dtype == torch.float32 and tuple(got.shape) == (5, 20), (
            fn.__name__, got.dtype, tuple(got.shape))
    print("OK")
    """
    out = _run(
        script,
        str(tmp_path / "f.fits"),
        str(tmp_path / "scratch.fits"),
        repr(use_cache),
        repr(mmap),
    )
    assert "OK" in out
