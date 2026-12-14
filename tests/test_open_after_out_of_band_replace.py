"""torchfits.open lists the file it opens, even one replaced out of band.

The HDU count came from read_num_hdus, which may answer from the per-path
metadata without opening the file (docs/architecture.md, SharedReadMeta). For
a file replaced by another program within the validation interval, it gave
the old count while the listing walked the new file: with fewer HDUs the open
failed ("Could not move to HDU"), and with more it left the last HDUs out.

Runs in a subprocess with a long validation interval, so the stale count is
certain rather than a race against the default one second.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

_SCRIPT = textwrap.dedent(
    """
    import os, shutil, sys, warnings
    import torch, torchfits

    warnings.simplefilter("ignore")
    d, mode, before, after = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])

    def make(path, n):
        torchfits.write(path, torch.zeros(2, 2), header={"WHICH": 0}, overwrite=True)
        for i in range(1, n):
            torchfits.insert_hdu(path, torch.full((i + 1,), float(i)), index=i,
                                 header={"WHICH": i})

    old, new = os.path.join(d, "old.fits"), os.path.join(d, "new.fits")
    make(old, before)
    make(new, after)
    target = os.path.join(d, "t.fits")
    shutil.copyfile(old, target)
    with torchfits.open(target) as hdul:
        assert len(hdul) == before
    if mode == "replace":
        shutil.copyfile(new, target + ".tmp")
        os.replace(target + ".tmp", target)
    else:
        with open(new, "rb") as src, open(target, "r+b") as dst:
            dst.write(src.read())
            dst.truncate()
    with torchfits.open(target) as hdul:
        print("open", len(hdul), [h.header.get("WHICH") for h in hdul])
    torchfits.insert_hdu(target, torch.ones(3), index=1, header={"WHICH": 99})
    with torchfits.open(target) as hdul:
        print("insert", len(hdul), [h.header.get("WHICH") for h in hdul])
    """
)


@pytest.mark.parametrize("mode", ["replace", "in_place"])
@pytest.mark.parametrize(("before", "after"), [(3, 2), (2, 3)])
def test_open_lists_the_file_it_opens(tmp_path, mode, before, after) -> None:
    env = dict(os.environ, TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS="3600000")
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(tmp_path), mode, str(before), str(after)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    which = list(range(after))
    assert proc.stdout.splitlines() == [
        f"open {after} {which}",
        f"insert {after + 1} {[which[0], 99, *which[1:]]}",
    ]
