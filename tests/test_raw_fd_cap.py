"""The shared read cache's raw-descriptor memo is bounded by TORCHFITS_MAX_CACHED_FDS.

This is the Python half of ``tests/cpp/test_raw_fd_retry.cpp``: SharedReadMeta
memoises each path's raw descriptor so a repeat read skips an ``open()``, and the
memo had no bound -- a loop over N files left N descriptors open for the life of
the process (measured on macOS with ``RLIMIT_NOFILE=64``: 90 reads held 64/64
descriptors and 199 of 200 further opens failed with EMFILE).

The cap is read once at native static init, so it can only be set in a child,
and the descriptors are per-process state, so they are counted there too. The
unbounded run (``TORCHFITS_MAX_CACHED_FDS=0``) is the control: it proves the
probe counts the memo at all, so a green bounded run is not vacuous.

Whole-image reads no longer use the memo: they pread/mmap through their own
CFITSIO handle's descriptor, the file version their metadata came from. The
probes read cutouts (``read_subset``), whose mapped reader still borrows the
memoised descriptor.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
import torch

import torchfits

_FD_PROBE = textwrap.dedent(
    """
    import os, sys
    import torchfits
    # torchfits imports torch lazily, on the first tensor result. torch's own
    # import can hold descriptors (seen with newer torch on Linux/Python 3.14+),
    # so load it before the baseline: only the read cache's memo is counted.
    import torch
    import torch.utils.dlpack

    paths = sys.argv[1:]

    def open_fds():
        d = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
        return len([e for e in os.listdir(d) if e.isdigit()])

    before = open_fds()
    for p in paths:
        torchfits.read_subset(p, 0, 0, 0, 4, 4)
    retained = open_fds() - before
    # Saving a different FITS file should preserve the warm read descriptors.
    torchfits.write(paths[0] + ".output.fits", torch.ones((4, 4)), overwrite=True)
    assert open_fds() - before == retained, "write flushed unrelated raw descriptors"
    print(retained)
    """
)

N_FILES = 40
CAP = 8


def _retained(paths: list[str], cap: int) -> int:
    env = {**os.environ, "TORCHFITS_MAX_CACHED_FDS": str(cap)}
    result = subprocess.run(
        [sys.executable, "-c", _FD_PROBE, *paths],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return int(result.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(
    not (os.path.isdir("/proc/self/fd") or os.path.isdir("/dev/fd")),
    reason="no per-process descriptor listing on this platform",
)
def test_shared_read_cache_does_not_retain_one_descriptor_per_path(tmp_path):
    data = torch.arange(64, dtype=torch.int16).reshape(8, 8)
    paths = []
    for i in range(N_FILES):
        path = str(tmp_path / f"f{i:03d}.fits")
        torchfits.write(path, data)
        paths.append(path)

    unbounded = _retained(paths, 0)
    assert unbounded >= N_FILES, (
        f"control: with the cap disabled {N_FILES} reads retained only "
        f"{unbounded} descriptors, so the probe is not measuring the memo"
    )
    bounded = _retained(paths, CAP)
    assert bounded <= CAP, (
        f"the shared read cache kept {bounded} descriptors open after "
        f"{N_FILES} reads with TORCHFITS_MAX_CACHED_FDS={CAP}"
    )


_RECENCY_PROBE = textwrap.dedent(
    """
    import os, sys
    import torchfits
    import torch
    import torch.utils.dlpack

    a, b, c, d = sys.argv[1:5]

    def open_paths():
        out = set()
        for e in os.listdir("/proc/self/fd"):
            try:
                out.add(os.readlink(os.path.join("/proc/self/fd", e)))
            except OSError:
                pass
        return out

    for p in (a, b, a, c, a, d):
        torchfits.read_subset(p, 0, 0, 0, 2, 2)
    held = open_paths()
    print(",".join(name for name, p in zip("abcd", (a, b, c, d)) if p in held))
    """
)


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="needs /proc/self/fd readlinks"
)
def test_raw_descriptor_cache_evicts_the_least_recently_read_path(tmp_path):
    # A repeat read moves its path to the most-recent end without rescanning
    # the list; eviction must still take the least recently read path.
    data = torch.arange(16, dtype=torch.int16).reshape(4, 4)
    paths = []
    for name in "abcd":
        path = os.path.realpath(str(tmp_path / f"{name}.fits"))
        torchfits.write(path, data)
        paths.append(path)
    env = {**os.environ, "TORCHFITS_MAX_CACHED_FDS": "2"}
    result = subprocess.run(
        [sys.executable, "-c", _RECENCY_PROBE, *paths],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines()[-1] == "a,d"
