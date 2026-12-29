"""Reads that take several looks at a file return one version of it.

Each request below is made again and again, and another program puts a new file
in place before its first look at the file, then before its second one, and so on
to the last. The answer is that of the old file or that of the new one, never some
of both. Open files raise an error that says so instead, and commands may fail.
"""

from __future__ import annotations

import builtins
import functools
import os
from pathlib import Path

import pytest
import torch

import torchfits
import torchfits._C
import torchfits._core
from torchfits import data, table
from torchfits.cli.main import main


def _image(shape, first, dtype):
    size = torch.Size(shape).numel()
    return (torch.arange(size) % 100 + first).to(dtype).reshape(shape)


def _header(name, first, cards):
    return {"EXTNAME": name, **{f"MARK{i}": first + i for i in range(cards)}}


def _write_images(path, new):
    """Three images; the new file has them in another order, size and type."""
    if new:
        shape, first, cards, names = (36, 44), 90, 60, ["MASK", "SCI", "IVAR"]
        dtypes = [torch.uint8, torch.int16, torch.float32]
    else:
        shape, first, cards, names = (30, 40), 1, 5, ["SCI", "IVAR", "MASK"]
        dtypes = [torch.float32, torch.float32, torch.uint8]
    primary = _image((4, 5), first, torch.int32)
    torchfits.write(path, primary, header=_header("PRIMARY", first, cards))
    for i, (name, dtype) in enumerate(zip(names, dtypes)):
        header = _header(name, first + 10 * i, cards)
        image = _image(shape, first + 10 * i, dtype)
        torchfits.insert_hdu(path, image, index=i + 1, header=header)


def _write_table(path, new):
    """A table; the new file has another number of rows and order of columns."""
    rows, first = (220, 1000) if new else (300, 5)
    columns = {
        "A": torch.arange(rows, dtype=torch.int32) + first,
        "B": torch.arange(rows, dtype=torch.float64) / 2 + first,
        "T": [f"{'x' * (i % 3 + new)}{i}" for i in range(rows)],
    }
    if new:
        columns = dict(reversed(columns.items()))
    schema = {"A": {"unit": "Jy" if new else "adu"}}
    header = _header("CAT", first, 53 if new else 3)
    table.write(path, columns, schema=schema, header=header)


def _write_compressed_table(path, new):
    plain = f"{path}.plain"
    _write_table(plain, new)
    assert main(["compress", plain, "-o", path, "--table"]) == 0


_WRITE = {
    "images": _write_images,
    "table": _write_table,
    "compressed table": _write_compressed_table,
}


@pytest.fixture(scope="module")
def versions(tmp_path_factory):
    directory = tmp_path_factory.mktemp("versions")
    made = {}
    for kind, write in _WRITE.items():
        paths = [directory / f"{kind}{new}.fits" for new in (0, 1)]
        for new, path in enumerate(paths):
            write(str(path), new)
        made[kind] = [path.read_bytes() for path in paths]
    return made


@pytest.fixture
def before_look(monkeypatch):
    """A function that sets what happens before the nth look at any file."""
    planned = []

    def look():
        if planned:
            left, change = planned.pop()
            if left:
                planned.append((left - 1, change))
            else:
                change()

    def watched(function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            look()
            return function(*args, **kwargs)

        return call

    for module in (torchfits._C, torchfits._core):
        for name in dir(module):
            function = getattr(module, name)
            if callable(function) and not isinstance(function, type):
                monkeypatch.setattr(module, name, watched(function))
    for name in ("stat", "lstat", "open"):
        monkeypatch.setattr(os, name, watched(getattr(os, name)))
    monkeypatch.setattr(builtins, "open", watched(open))

    def plan(n, change):
        planned[:] = [(n, change)]
        return planned

    return plan


def _plain(value):
    """Something to compare by its text."""
    if isinstance(value, torch.Tensor):
        return str(value.dtype), value.tolist()
    if isinstance(value, torchfits.Header):
        return [tuple(card) for card in value.cards]
    if hasattr(value, "to_pylist"):
        return str(value.schema), value.to_pylist()
    if isinstance(value, dict):
        return [(name, _plain(one)) for name, one in value.items()]
    if isinstance(value, (list, tuple)):
        return [_plain(one) for one in value]
    return value


def _open(read):
    """*read* of an HDU of an open file, with the header that the list has."""

    def ask(path):
        with torchfits.open(path) as hdul:
            hdu = hdul["CAT" if "CAT" in hdul else "SCI"]
            return hdu.header, read(hdu)

    return ask


def _made_by(*words, suffix=".fits"):
    """What a command writes."""

    def ask(path):
        out = Path(f"{path}.out{suffix}")
        out.unlink(missing_ok=True)
        command, *options = words
        if main([command, path, "-o", str(out), *options]):
            raise RuntimeError("the command failed")
        return out.read_bytes()

    return ask


def _multiband(path):
    band = data.Band("a", sci=("SCI", 1), ivar="IVAR", mask="MASK")
    return data.FitsMultiBandDataset([path], [band])[0]


_REQUESTS = {
    "images": {
        "bands": data.discover_bands,
        "multi-band dataset": _multiband,
        "open image": _open(lambda hdu: hdu.to_tensor()),
        "open image, cut": _open(lambda hdu: hdu.data[2:9, 3:12]),
        "open image, chunks": _open(lambda hdu: list(hdu.chunks((7,)))),
        "arith": _made_by("arith", "--op", "add", "--value", "1", "-e", "1"),
        "cutout": _made_by("cutout", "-e", "1", "--box", "2,3,9,9"),
        "transform": _made_by("transform", "--name", "ZScaleNormalize", "-e", "1"),
        "compress": _made_by("compress"),
        "copy": _made_by("copy", "-e", "2,1"),
        "png": _made_by("convert", "--bands", "1", suffix=".png"),
    },
    "table": {
        "open table": _open(lambda hdu: hdu.read()),
        "open table, rows": _open(lambda hdu: list(hdu.iter_rows(batch_size=90))),
        "open table, arrow": _open(lambda hdu: hdu.to_arrow()),
        "open table, scan": _open(lambda hdu: list(hdu.scan_arrow(batch_size=90))),
        "open table, reader": _open(lambda hdu: list(hdu.reader_arrow(batch_size=90))),
        "open table, head": _open(lambda hdu: hdu.select(["B"]).head(9).read()),
        "fits": _made_by("convert", "--to", "fits", "-c", "A,T"),
    },
    "compressed table": {
        "csv": _made_by("convert", "--to", "csv", suffix=".csv"),
        "decompress": _made_by("decompress"),
    },
}


@pytest.mark.parametrize(
    "kind, name", [(kind, name) for kind, asks in _REQUESTS.items() for name in asks]
)
def test_an_answer_is_of_one_version(versions, before_look, tmp_path, kind, name):
    ask = _REQUESTS[kind][name]
    path = str(tmp_path / "file.fits")

    def put(new):
        Path(f"{path}.new").write_bytes(versions[kind][new])
        os.replace(f"{path}.new", path)

    answers = []
    for new in (0, 1):
        put(new)
        answers.append(repr(_plain(ask(path))))
    assert answers[0] != answers[1]

    seen = set()
    for look in range(1000):
        put(0)
        left = before_look(look, lambda: put(1))
        try:
            answer = repr(_plain(ask(path)))
        except RuntimeError as error:
            assert "replaced on disk after" in str(error) or "command" in str(error)
        else:
            assert answer in answers, f"a mixture after look {look}"
            seen.add(answers.index(answer))
        if left:  # there was no such look
            break
    assert seen == {0, 1}


def test_an_open_file_that_is_replaced_by_the_same_one(versions, tmp_path):
    """Data belong to the header in the list if the new file has that header."""
    path = tmp_path / "file.fits"
    path.write_bytes(versions["images"][0])
    with torchfits.open(str(path)) as hdul:
        image = hdul["SCI"].to_tensor()
        other = tmp_path / "other.fits"
        other.write_bytes(versions["images"][0])
        os.replace(other, path)
        assert torch.equal(hdul["SCI"].to_tensor(), image)
        assert torch.equal(hdul["SCI"].data[:, :], image)


NAMED = {"EXTNAME": "SCI"}


def test_an_open_file_that_this_process_replaces(versions, tmp_path):
    """A write by this process is no surprise: the list goes on, as ever."""
    path = tmp_path / "file.fits"
    path.write_bytes(versions["images"][0])
    with torchfits.open(str(path)) as hdul:
        image = _image((30, 40), 7, torch.float32)
        hdus = [torchfits.TensorHDU(), torchfits.TensorHDU(image, header=NAMED)]
        torchfits.write(str(path), torchfits.HDUList(hdus), overwrite=True)
        assert torch.equal(hdul["SCI"].to_tensor(), image)
        # It has no HDU that would belong to the header in the list.
        torchfits.write(str(path), [image, image], overwrite=True)
        with pytest.raises(RuntimeError, match="open it again"):
            hdul["SCI"].to_tensor()


def test_an_open_file_that_another_program_edits(versions, tmp_path):
    """Changes in place do not end an open file."""
    path = tmp_path / "file.fits"
    path.write_bytes(versions["images"][0])
    with torchfits.open(str(path)) as hdul:
        content = path.read_bytes().replace(b"MARK1   =", b"MARK9   =")
        with open(path, "r+b") as file:
            file.write(content)
        assert hdul["SCI"].to_tensor().shape == (30, 40)
