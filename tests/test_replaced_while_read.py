"""Files that another program replaces while threads read them by name.

Every read has to return one of the files as a whole: never the header of one
with the rows of another, or the HDU of another name.
"""

import os
import statistics
import subprocess
import sys
import threading
import time

import pytest
import torch

import torchfits

N_VERSIONS = 4
SECONDS = 0.5

# Gives one name to different files every few milliseconds, or slower where a read
# takes longer: no read could find one file otherwise. A file has the name
# again after more than 10 ms, so that its times or those of a link to it differ.
REPLACE = """
import itertools, os, random, shutil, sys, time
name, pause, *files = sys.argv[1:]
# macOS can answer "Invalid argument" to a program that opens a symbolic link at
# the moment when it is replaced.
link = shutil.copyfile if sys.platform == "darwin" else os.symlink
for file in itertools.cycle(files):
    link(file, name + ".new")
    os.replace(name + ".new", name)
    time.sleep(float(pause) * (1 + random.expovariate(3)))
"""


def _link(file, name):
    if os.path.lexists(name):
        os.unlink(name)
    os.symlink(file, name)


def _stress(tmp_path, write, read):
    """Lets two threads read while a process replaces the file."""
    files = [str(tmp_path / f"{v}.fits") for v in range(N_VERSIONS)]
    for v, file in enumerate(files):
        write(file, v)
    path = str(tmp_path / "now.fits")
    seconds = []
    for file in [files[0], *files[::-1]]:
        _link(file, path)
        start = time.monotonic()
        read(path)
        seconds.append(time.monotonic() - start)
    # Without the first read, which also imports modules.
    pause = max(0.003, 3 * statistics.median(seconds[1:]))
    failures = []
    stop = threading.Event()

    def loop():
        try:
            while not stop.is_set():
                read(path)
        except Exception as error:
            failures.append(error)
            stop.set()

    order = [*files[1:], files[0]]  # now it names files[0]
    first = os.lstat(path)
    command = [sys.executable, "-I", "-c", REPLACE, path, str(pause), *order]
    replacer = subprocess.Popen(command)
    threads = [threading.Thread(target=loop) for _ in range(2)]
    try:
        # Not samefile(), which opens the link: see REPLACE for macOS.
        while os.path.samestat(os.lstat(path), first):
            assert replacer.poll() is None
            time.sleep(0.001)
        for thread in threads:
            thread.start()
        stop.wait(timeout=SECONDS)
        assert replacer.poll() is None
    finally:
        stop.set()
        replacer.kill()
        replacer.wait()
        for thread in threads:
            if thread.ident is not None:
                thread.join()
    assert not failures, failures[0]
    # What is remembered about a version has to be about that version.
    for file in files:
        _link(file, path)
        read(path)


# ---- tables ----------------------------------------------------------------


def _write_table(path, v):
    """A table of which every cell and the number of rows say which version it is."""
    n = 40 + 25 * v
    columns = {"pad": torch.zeros((n, 3), dtype=torch.int16)} if v % 2 else {}
    columns["a"] = torch.full((n,), v, dtype=torch.int32)
    columns["b"] = torch.full((n,), float(v), dtype=torch.float64)
    columns["cells"] = [
        torch.full((1 + i % 5,), v, dtype=torch.int32) for i in range(n)
    ]
    torchfits.table.write(path, columns, overwrite=True)


def _check_table(read):
    v = int(read["a"][0])
    n = 40 + 25 * v
    assert read["a"].tolist() == [v] * n
    assert read["b"].tolist() == [v] * n
    if "cells" in read:
        assert set(torch.cat(read["cells"]).tolist()) == {v}


def _check_batches(batches):
    read = {"a": [], "b": []}
    try:
        for batch in batches:
            for name, values in read.items():
                values.append(batch[name])
    except RuntimeError as error:
        assert read["a"] and "replaced on disk after the scan started" in str(error)
        return
    _check_table({name: torch.cat(values) for name, values in read.items()})


@pytest.mark.parametrize(
    "options",
    [
        {"columns": ["a", "b"]},
        {"columns": ["a", "b"], "where": "a >= 0"},
        {"where": "a >= 0"},
        {},
    ],
    ids=str,
)
def test_a_read_of_a_table_returns_one_file(tmp_path, options):
    _stress(
        tmp_path,
        _write_table,
        lambda path: _check_table(torchfits.table.read_torch(path, hdu=1, **options)),
    )


@pytest.mark.parametrize("where", [None, "a >= 0", "a >= 0 OR b >= 0"])
def test_a_scan_returns_one_file(tmp_path, where):
    _stress(
        tmp_path,
        _write_table,
        lambda path: _check_batches(
            torchfits.table.scan_torch(
                path, hdu=1, columns=["a", "b"], batch_size=10, where=where
            )
        ),
    )


@pytest.mark.parametrize("where", [None, "a >= 0", "a >= 0 OR b >= 0"])
@pytest.mark.parametrize("scan", ["scan", "scan_torch"])
def test_a_scan_of_a_file_that_is_replaced(tmp_path, scan, where):
    """It goes on with its file, or says that the file is gone."""
    path = str(tmp_path / "table.fits")
    _write_table(path, 1)
    _write_table(path + ".new", 3)
    batches = getattr(torchfits.table, scan)(
        path, hdu=1, columns=["a"], batch_size=10, where=where
    )
    seen = [next(batches)]
    os.replace(path + ".new", path)
    if scan == "scan" and where != "a >= 0":
        seen += batches
        assert [int(v) for batch in seen for v in batch["a"].tolist()] == [1] * 65
    else:
        with pytest.raises(RuntimeError, match="replaced on disk"):
            next(batches)
    # A file that is replaced before the first batch is read instead.
    _write_table(path, 1)
    _write_table(path + ".new", 3)
    batches = getattr(torchfits.table, scan)(
        path, hdu=1, columns=["a"], batch_size=10, where=where
    )
    os.replace(path + ".new", path)
    assert [int(v) for batch in batches for v in batch["a"].tolist()] == [3] * 115


@pytest.mark.parametrize(
    "scan, function",
    [
        ("scan", "read_fits_table_filtered_raw"),
        ("scan_torch", "read_fits_table_filtered"),
    ],
)
def test_a_link_that_names_another_file_during_one_batch(
    tmp_path, monkeypatch, scan, function
):
    """The link names the file of the scan again when the batch has been read."""
    import torchfits._C as cpp

    path = str(tmp_path / "now.fits")
    for v in (1, 3):
        _write_table(str(tmp_path / f"{v}.fits"), v)
    os.symlink("1.fits", path)

    def name(v):
        time.sleep(0.02)  # the time of a link can have steps of 10 ms
        os.symlink(f"{v}.fits", path + ".new")
        os.replace(path + ".new", path)

    batches = getattr(torchfits.table, scan)(
        path, hdu=1, columns=["a"], batch_size=10, where="a >= 0"
    )
    assert set(next(batches)["a"].tolist()) == {1}
    read = getattr(cpp, function)

    def read_the_other(*args, **kwargs):
        name(3)
        try:
            return read(*args, **kwargs)
        finally:
            name(1)

    monkeypatch.setattr(cpp, function, read_the_other)
    with pytest.raises(RuntimeError, match="replaced on disk"):
        next(batches)


# ---- images ----------------------------------------------------------------


def _write_images(path, v, compress):
    """The image SCI, whose pixels and shape say which version it is.

    Its HDU has another number in every version.
    """
    dtype = [torch.int16, torch.float32, torch.int32, torch.uint8][v]
    sci = torch.full((40 + 8 * v, 50 + 16 * v), v + 1, dtype=dtype)
    torchfits.write(path, torch.zeros(0), overwrite=True)
    for i in range(v):
        torchfits.insert_hdu(path, torch.zeros(3, 3), header={"EXTNAME": f"PAD{i}"})
    header = {"EXTNAME": "SCI", "VERSION": v}
    torchfits.insert_hdu(path, sci, index=v + 1, header=header, compress=compress)


def _check_image(image):
    v = int(image[0, 0]) - 1
    assert image.shape == (40 + 8 * v, 50 + 16 * v)
    assert (image == v + 1).all()


def _check_list(images):
    first, image, again, same = images
    _check_image(image)
    assert torch.equal(image, same) and torch.equal(first, again)
    assert (first.shape == image.shape) == (image[0, 0] == 1)


def _check_header(header):
    v = header["VERSION"]
    assert header["EXTNAME"] == "SCI"
    assert header.get("ZNAXIS2", header["NAXIS2"]) == 40 + 8 * v


def _check_pair(image, header):
    _check_image(image)
    _check_header(header)
    assert header["VERSION"] == int(image[0, 0]) - 1


def _check_corner(cutout):
    v = int(cutout[0, 0]) - 1
    assert (cutout == v + 1).all()


IMAGE_READS = {
    "read": lambda path: _check_image(torchfits.read(path, hdu="SCI")),
    "read_tensor": lambda path: _check_image(torchfits.read_tensor(path, "SCI")),
    "list": lambda path: _check_list(torchfits.read(path, hdu=[1, "SCI", 1, "SCI"])),
    "read_hdus": lambda path: _check_list(
        torchfits.read_hdus(path, [1, "SCI", 1, "SCI"])
    ),
    "read_header": lambda path: _check_header(torchfits.read_header(path, "SCI")),
    "read with header": lambda path: _check_pair(
        *torchfits.read(path, hdu="SCI", return_header=True)
    ),
    "read_tensor with header": lambda path: _check_pair(
        *torchfits.read_tensor(path, "SCI", return_header=True)
    ),
    "read_hdus with headers": lambda path: [
        _check_pair(*pair)
        for pair in zip(*torchfits.read_hdus(path, ["SCI", "SCI"], return_header=True))
    ],
    "read_subset": lambda path: _check_corner(
        torchfits.read_subset(path, "SCI", 30, 20, 60, 45)
    ),
}


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
@pytest.mark.parametrize("read", IMAGE_READS.values(), ids=IMAGE_READS.keys())
def test_a_read_of_an_image_returns_one_file(tmp_path, read, compress):
    _stress(tmp_path, lambda path, v: _write_images(path, v, compress), read)


# ---- one read --------------------------------------------------------------


def _change_after_first_look(monkeypatch, change, times):
    """Calls *change* between the look at the header and the read of the data."""
    from torchfits._io_engine import hdu_api

    resolve = hdu_api._resolve_hdu_index
    looks = []

    def resolve_and_change(*args, **options):
        index = resolve(*args, **options)
        looks.append(index)
        if len(looks) <= times:
            change()
        return index

    monkeypatch.setattr(hdu_api, "_resolve_hdu_index", resolve_and_change)
    return looks


def test_a_file_that_is_replaced_all_the_time(tmp_path, monkeypatch):
    from torchfits._io_engine import one_version

    path, new = str(tmp_path / "now.fits"), str(tmp_path / "new.fits")
    _write_images(path, 1, False)

    def replace():
        _write_images(new, 2, False)
        os.replace(new, path)

    looks = _change_after_first_look(monkeypatch, replace, times=1)
    assert torchfits.read_header(path, "SCI")["VERSION"] == 2
    assert looks == [2, 3]
    monkeypatch.setattr(one_version, "_SECONDS", 0.0)
    looks = _change_after_first_look(monkeypatch, replace, times=10**6)
    with pytest.raises(RuntimeError, match="replaced on disk each time"):
        torchfits.read_header(path, "SCI")
    assert len(looks) == 3


def test_a_file_that_grows_all_the_time(tmp_path, monkeypatch):
    """It is the same file, so its reads do not wait for the end of the writes."""
    path = str(tmp_path / "now.fits")
    _write_images(path, 1, False)

    def grow():
        with open(path, "ab") as file:
            file.write(bytes(2880))

    looks = _change_after_first_look(monkeypatch, grow, times=10**6)
    assert torchfits.read_header(path, "SCI")["VERSION"] == 1
    assert len(looks) == 2


def test_a_name_that_moved_within_the_last_second(tmp_path):
    path, new = str(tmp_path / "now.fits"), str(tmp_path / "new.fits")
    _write_images(path, 1, False)
    _write_images(new, 2, False)
    _check_image(torchfits.read_tensor(path, "SCI"))
    os.replace(new, path)
    image = torchfits.read_tensor(path, "SCI")
    _check_image(image)
    assert image[0, 0] == 3
