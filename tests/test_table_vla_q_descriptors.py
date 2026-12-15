"""64-bit 'Q' heap descriptors on write and on every read path.

Writers emitted only 32-bit 'P' descriptors, which cannot address a heap past
2^31 - 1 bytes. A schema 'Q' must be kept by every writer, and every reader
must serve 'Q' columns like 'P' ones. The automatic switch past 2 GiB (table
write, stream writer, appends) is exercised by tests/test_scale_large.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
import torchfits.table as T
from torchfits.data import FitsTableDataset

ROWS = [np.arange(i % 5 + 1, dtype=np.int32) * (i + 1) for i in range(23)]
IDS = np.arange(23, dtype=np.int64)


def _tforms(path: str) -> list[str]:
    header = torchfits.read_header(path, hdu=1)
    return [str(header[f"TFORM{i}"]) for i in range(1, int(header["TFIELDS"]) + 1)]


def _code(tform: str) -> str:
    """'1QJ(7)' -> 'QJ': descriptor and element letters."""
    return tform.lstrip("0123456789").split("(")[0]


def _assert_rows(values, expected) -> None:
    assert len(values) == len(expected)
    for got, want in zip(values, expected):
        np.testing.assert_array_equal(np.asarray(got), want)


@pytest.fixture
def q_table(tmp_path):
    path = str(tmp_path / "q.fits")
    T.write(
        path,
        {"id": IDS, "v": ROWS},
        schema={"id": {"format": "K"}, "v": {"format": "1QJ"}},
        overwrite=True,
    )
    return path


def test_write_keeps_schema_q_descriptor(q_table):
    tforms = _tforms(q_table)
    assert _code(tforms[1]) == "QJ"
    assert int(torchfits.read_header(q_table, hdu=1)["NAXIS1"]) == 8 + 16


@pytest.mark.parametrize("mmap", [False, True])
def test_q_column_reads_on_every_path(q_table, mmap):
    data = T.read_torch(q_table, hdu=1, mmap=mmap)
    _assert_rows(data["v"], ROWS)
    np.testing.assert_array_equal(data["id"].numpy(), IDS)

    window = T.read_torch(q_table, hdu=1, start_row=5, num_rows=7, mmap=mmap)
    _assert_rows(window["v"], ROWS[4:11])

    arrow = T.read(q_table, hdu=1, mmap=mmap)
    _assert_rows(arrow.column("v").to_pylist(), ROWS)

    keep = [i for i in range(len(IDS)) if IDS[i] >= 17]
    filtered = T.read_torch(q_table, hdu=1, where="id >= 17", mmap=mmap)
    _assert_rows(filtered["v"], [ROWS[i] for i in keep])
    filtered_arrow = T.read(q_table, hdu=1, where="id >= 17", mmap=mmap)
    _assert_rows(filtered_arrow.column("v").to_pylist(), [ROWS[i] for i in keep])

    batches = list(T.scan(q_table, hdu=1, batch_size=6, mmap=mmap))
    scanned = [row for batch in batches for row in batch.column("v").to_pylist()]
    _assert_rows(scanned, ROWS)


def test_q_column_reads_through_datasets(q_table):
    eager = FitsTableDataset(q_table, columns=["v"], return_label=False)
    lazy = FitsTableDataset(
        q_table, columns=["v"], return_label=False, lazy=True, block_rows=4
    )
    for ds in (eager, lazy):
        assert len(ds) == len(ROWS)
        for i in (0, 4, 22):
            np.testing.assert_array_equal(ds[i]["v"].numpy(), ROWS[i])


def test_append_and_insert_rows_on_q_column(q_table):
    extra = [np.array([7, 8, 9], dtype=np.int32), np.array([], dtype=np.int32)]
    T.append_rows(q_table, {"id": np.array([100, 101]), "v": extra})
    T.insert_rows(
        q_table, {"id": np.array([200]), "v": [np.array([1], dtype=np.int32)]}, row=0
    )
    assert _code(_tforms(q_table)[1]) == "QJ"
    data = T.read_torch(q_table, hdu=1)
    _assert_rows(data["v"], [np.array([1])] + ROWS + extra)


def test_stream_writer_keeps_schema_q_descriptor(tmp_path):
    path = str(tmp_path / "stream.fits")
    with T.writer(path, schema={"v": {"format": "1QE"}}, overwrite=True) as w:
        for start in range(0, 23, 5):
            w.write({"v": [r.astype(np.float32) for r in ROWS[start : start + 5]]})
    assert _code(_tforms(path)[0]) == "QE"
    _assert_rows(T.read_torch(path, hdu=1)["v"], ROWS)


def test_insert_and_replace_column_with_q_format(tmp_path):
    path = str(tmp_path / "cols.fits")
    T.write(path, {"id": IDS}, overwrite=True)
    T.insert_column(path, "v", ROWS, format="QJ")
    assert _code(_tforms(path)[1]) == "QJ"
    _assert_rows(T.read_torch(path, hdu=1)["v"], ROWS)

    doubled = [2 * r for r in ROWS]
    T.replace_column(path, "v", doubled)
    assert _code(_tforms(path)[1]) == "QJ"
    _assert_rows(T.read_torch(path, hdu=1)["v"], doubled)


def test_header_tform_card_does_not_relabel_q_descriptors(tmp_path):
    """A 'PJ' TFORM card in the header parses like 'QJ' but is half as wide."""
    path = str(tmp_path / "card.fits")
    T.write(
        path,
        {"v": ROWS},
        schema={"v": {"format": "1QJ"}},
        header={"TFORM1": "1PJ(5)"},
        overwrite=True,
    )
    assert _code(_tforms(path)[0]) == "QJ"
    _assert_rows(T.read_torch(path, hdu=1)["v"], ROWS)


def test_q_descriptors_match_astropy_and_fitsio(q_table):
    fits = pytest.importorskip("astropy.io.fits")
    with fits.open(q_table) as hdul:
        _assert_rows(list(hdul[1].data["v"]), ROWS)
    fitsio = pytest.importorskip("fitsio")
    _assert_rows(list(fitsio.read(q_table, ext=1, vstorage="object")["v"]), ROWS)


def test_q_column_moves_to_device(q_table):
    data = T.read_torch(q_table, hdu=1, device="meta")
    assert all(
        isinstance(t, torch.Tensor) and t.device.type == "meta" for t in data["v"]
    )
    assert [t.shape[0] for t in data["v"]] == [len(r) for r in ROWS]


@pytest.mark.parametrize(
    "fmt, dtype, tnull",
    [
        ("1QJ", np.int32, -(2**31)),
        ("1QB", np.uint8, 228),
        ("1QK", np.int64, -(2**63)),
    ],
)
@pytest.mark.parametrize("how", ["hdul.write", "torchfits.write"])
def test_an_hdu_rewrite_keeps_a_q_columns_tnull(tmp_path, fmt, dtype, tnull, how):
    # The rewrite writes 'P' descriptors (its heap is small) and dropped
    # the TNULL with the 'Q' TFORM: the nulls read back as numbers.
    src = str(tmp_path / "src.fits")
    cells = [np.array([tnull, 3, 40], dtype), np.array([5], dtype)]
    T.write(src, {"v": cells}, schema={"v": {"format": fmt, "null": tnull}})
    out = str(tmp_path / "out.fits")
    with torchfits.open(src) as hdul:
        if how == "hdul.write":
            hdul.write(out)
        else:
            torchfits.write(out, hdul)
    assert torchfits.read_header(out, 1)["TNULL1"] == tnull
    assert T.read(out).column("v").to_pylist() == [[None, 3, 40], [5]]
