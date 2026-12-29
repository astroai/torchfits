"""A child process of a fork, and the files that its parent has open.

It has a copy of each reader and each writer. The readers must give both the right
bytes. An unfinished file is that of the parent alone.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


def run(script, *args):
    code = textwrap.dedent(script)
    done = subprocess.run(
        [sys.executable, "-c", code, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr[-4000:]
    return done.stdout


READS = """
    import os, random, sys
    import torch, torchfits

    folder, what = sys.argv[1:]
    path = os.path.join(folder, "a.fits")
    image = torch.arange(900 * 700, dtype=torch.int32).reshape(900, 700)
    if what == "rows":
        torchfits.table.write(path, {"a": image.flatten()})
        rows = torchfits.open_table_reader(path)
        read = lambda y, x: rows.read_torch(["a"], y * 700 + 1, 700)["a"][x : x + 9]
        right = lambda y, x: image[y, x : x + 9]
    else:
        packed = what.startswith("compressed")
        torchfits.write(path, image, **({"compress": "RICE_1"} if packed else {}))
        if what.endswith("list"):
            hdu = torchfits.open(path)[int(packed)]
            read = lambda y, x: hdu.data[y : y + 9, x : x + 9]
        else:
            cutout = torchfits.open_subset_reader(path, hdu=int(packed))
            read = lambda y, x: cutout(x, y, x + 9, y + 9)
        right = lambda y, x: image[y : y + 9, x : x + 9]

    def wrong(seed):
        numbers = random.Random(seed)
        places = [(numbers.randrange(891), numbers.randrange(691)) for _ in range(300)]
        return sum(not torch.equal(read(*at).int(), right(*at)) for at in places)

    assert wrong(0) == 0
    children = []
    for seed in range(1, 4):
        pid = os.fork()
        if pid == 0:
            code = 99
            try:
                code = min(wrong(seed), 98)
            finally:
                os._exit(code)
        children.append(pid)
    failed = wrong(4)
    codes = [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in children]
    assert (failed, codes) == (0, [0, 0, 0]), (failed, codes)
"""


@pytest.mark.parametrize(
    "what",
    ["list", "compressed list", "cutouts", "compressed cutouts", "rows"],
)
def test_a_child_and_its_parent_read_the_same_file(tmp_path, what):
    """They had one position in the file: each got the bytes of the other's place."""
    run(READS, tmp_path, what)
