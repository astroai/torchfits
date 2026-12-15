"""In-place table edits refuse a file compressed as a whole.

``append_rows``, ``insert_rows``, ``update_rows``, ``delete_rows``,
``rename_columns`` and ``drop_columns`` change the file in place, which a
gzip-, bzip2-, ... wrapped file cannot be. They failed in CFITSIO with
``RuntimeError: Failed to open FITS file for writing: cannot write to
readonly file`` (a zip, pack or LZH file with another error); they now raise
the ``ValueError`` ``update_header`` and ``write_subset`` give, naming the
compression, before anything is written. ``insert_column`` still rewrites
the file and compresses it again.
"""

import bz2
import gzip
import zipfile

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

EDITS = {
    "append_rows": lambda p: table.append_rows(p, {"a": np.array([9], np.int32)}),
    "insert_rows": lambda p: table.insert_rows(
        p, {"a": np.array([9], np.int32)}, row=1
    ),
    "update_rows": lambda p: table.update_rows(
        p, {"a": np.array([7], np.int32)}, (1, 2)
    ),
    "update_rows_cfitsio": lambda p: table.update_rows(
        p, {"a": np.array([7], np.int32)}, (1, 2), mmap=False
    ),
    "delete_rows": lambda p: table.delete_rows(p, 0),
    "rename_columns": lambda p: table.rename_columns(p, {"a": "b"}),
    "drop_columns": lambda p: table.drop_columns(p, ["s"]),
}


def _plain(tmp_path):
    path = tmp_path / "t.fits"
    data = {"a": np.arange(3, dtype=np.int32), "s": np.array(["x", "yy", "z"])}
    table.write(str(path), data)
    return path


def _gzip(plain, out):
    out.write_bytes(gzip.compress(plain.read_bytes()))


def _bzip2(plain, out):
    out.write_bytes(bz2.compress(plain.read_bytes()))


def _zip(plain, out):
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr(plain.name, plain.read_bytes())


def _magic(head):
    def wrap(plain, out):
        out.write_bytes(head + plain.read_bytes())

    return wrap


WRAPPERS = [
    ("gzip", ".gz", _gzip),
    ("bzip2", ".bz2", _bzip2),
    ("zip", ".zip", _zip),
    ("pack", ".z", _magic(b"\x1f\x1e")),
    ("LZH", ".lzh", _magic(b"\x1f\xa0")),
]


@pytest.mark.parametrize("edit", sorted(EDITS))
@pytest.mark.parametrize(
    "wrapper, suffix, wrap", WRAPPERS, ids=[w[0] for w in WRAPPERS]
)
def test_in_place_table_edit_refuses_a_wrapped_file(
    tmp_path, edit, wrapper, suffix, wrap
):
    plain = _plain(tmp_path)
    wrapped = tmp_path / f"t.fits{suffix}"
    wrap(plain, wrapped)
    blob = wrapped.read_bytes()

    with pytest.raises(ValueError, match=f"{wrapper}-compressed as a whole"):
        EDITS[edit](str(wrapped))
    assert wrapped.read_bytes() == blob
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [plain.name, wrapped.name]
    )


@pytest.mark.parametrize("edit", sorted(EDITS))
def test_in_place_table_edit_of_a_plain_file_is_unchanged(tmp_path, edit):
    path = str(_plain(tmp_path))
    EDITS[edit](path)
    assert table.read(path).num_rows in (2, 3, 4)


@pytest.mark.parametrize("edit", sorted(EDITS))
def test_tile_compressed_hdus_in_a_plain_file_are_unaffected(tmp_path, edit):
    # A tile-compressed image (an uncompressed container, as fpack writes)
    # ahead of the table: the file is not compressed as a whole.
    path = str(tmp_path / "t.fits")
    image = torchfits.TensorHDU(torch.arange(64.0).reshape(8, 8))
    torchfits.write(path, torchfits.HDUList([image]), compress=True)
    columns = {"a": torch.arange(3, dtype=torch.int32), "s": ["x", "yy", "z"]}
    torchfits.insert_hdu(path, columns, index=2)
    hdu = 2
    if edit.startswith("update"):
        table.update_rows(path, {"a": np.array([7], np.int32)}, (1, 2), hdu=hdu)
    elif edit == "append_rows":
        table.append_rows(path, {"a": np.array([9], np.int32)}, hdu=hdu)
    elif edit == "insert_rows":
        table.insert_rows(path, {"a": np.array([9], np.int32)}, row=1, hdu=hdu)
    elif edit == "delete_rows":
        table.delete_rows(path, 0, hdu=hdu)
    elif edit == "rename_columns":
        table.rename_columns(path, {"a": "b"}, hdu=hdu)
    else:
        table.drop_columns(path, ["s"], hdu=hdu)
    assert torchfits.read(path, hdu=1).shape == (8, 8)


def test_a_tile_compressed_table_keeps_its_own_refusal(tmp_path):
    path = str(tmp_path / "z.fits")
    table.write(path, {"a": np.arange(3, dtype=np.int32)}, compress=True)
    with pytest.raises(ValueError, match="tile-compressed table"):
        table.append_rows(path, {"a": np.array([9], np.int32)})


def test_insert_column_still_rewrites_a_gzip_file(tmp_path):
    plain = _plain(tmp_path)
    wrapped = tmp_path / "t.fits.gz"
    _gzip(plain, wrapped)
    table.insert_column(str(wrapped), "b", np.array([1.5, 2.5, 3.5]))
    assert wrapped.read_bytes()[:2] == b"\x1f\x8b"
    got = table.read(str(wrapped))
    assert got.column_names == ["a", "s", "b"]
    assert got["b"].to_pylist() == [1.5, 2.5, 3.5]
