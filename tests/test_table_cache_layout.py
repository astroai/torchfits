"""``cache_layout=`` on the table datasets (decoded cache entries for tables).

``"blocks"`` stores each fixed-width column of a table HDU as a page-aligned
array in the blocks entry; the datasets map the columns they need instead of
reading the file. Rows must be exactly those of a plain read -- eager, lazy
and streaming, with ``columns=``, ``where=`` and ``row_slice=`` -- and a read
needing a column the entry does not hold falls back to the file.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import _decoded
from torchfits.data import FitsTableDataset, FitsTableIterableDataset


@pytest.fixture
def table(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    rng = np.random.default_rng(1)
    n = 500
    path = tmp_path / "cat.fits"
    torchfits.table.write(
        str(path),
        {
            "ID": np.arange(n, dtype=np.int64),
            "MAG": rng.uniform(15, 25, n).astype(np.float32),
            "VEC": rng.normal(size=(n, 3)),
            "FLAG": rng.integers(0, 2, n).astype(bool),
            "NAME": np.array([f"s{i}".encode() for i in range(n)]),
        },
        compress=True,  # tile-compressed: the decoded layout saves the decode
    )
    return str(path)


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    return a == b


CASES = [
    {},
    {"columns": ["ID", "VEC"]},
    {"where": "MAG < 18"},
    {"columns": ["ID"], "where": "MAG < 18", "row_slice": (100, 400)},
    {"where": "NAME == 's7' OR ID > 490"},
]


@pytest.mark.parametrize("layout", ["blocks", "fits"])
@pytest.mark.parametrize(
    "kwargs", CASES, ids=["all", "columns", "where", "mixed", "string-where"]
)
def test_table_datasets_with_cache_layout_match_plain_reads(table, layout, kwargs):
    for lazy in (False, True):
        plain = FitsTableDataset(table, return_label=False, lazy=lazy, **kwargs)
        decoded = FitsTableDataset(
            table, return_label=False, lazy=lazy, cache_layout=layout, **kwargs
        )
        assert len(plain) == len(decoded) > 0
        assert all(_same(plain[i], decoded[i]) for i in range(0, len(plain), 7))
    for as_batches in (False, True):
        it_plain = list(
            FitsTableIterableDataset(
                table, batch_size=64, as_batches=as_batches, **kwargs
            )
        )
        it_dec = list(
            FitsTableIterableDataset(
                table,
                batch_size=64,
                as_batches=as_batches,
                cache_layout=layout,
                **kwargs,
            )
        )
        assert _same(it_plain, it_dec)


def test_blocks_entry_holds_the_columns_and_is_used(table, monkeypatch):
    ds = FitsTableDataset(table, return_label=False, cache_layout="blocks")
    entry = _decoded.derived_path(_decoded.origin_of(table), "blocks")
    stored = _decoded.open_blocks(entry).table(1)
    assert set(stored["columns"]) == {"ID", "MAG", "VEC", "FLAG", "NAME"}
    # A second dataset reads the mapped columns: the file's table reader is
    # never called.
    import torchfits.data as data

    def boom(*args, **kwargs):
        raise AssertionError("read the file instead of the blocks entry")

    monkeypatch.setattr(data, "_native_table_read", boom)
    again = FitsTableDataset(table, return_label=False, cache_layout="blocks")
    assert _same(ds[3], again[3])


def test_blocks_entry_spares_the_ztable_decode(table, monkeypatch):
    """With every needed column in the blocks entry, no dataset decodes the
    tile-compressed table (eager, lazy, where=, streaming)."""
    FitsTableDataset(table, return_label=False, cache_layout="blocks")  # derive
    from torchfits._table import ztable

    def boom(*args, **kwargs):
        raise AssertionError("decoded the ZTABLE despite the blocks entry")

    monkeypatch.setattr(ztable, "localize", boom)
    for lazy in (False, True):
        ds = FitsTableDataset(
            table,
            return_label=False,
            lazy=lazy,
            where="NAME == 's7' OR ID > 490",
            cache_layout="blocks",
        )
        assert [int(ds[i]["ID"]) for i in range(len(ds))] == [7, *range(491, 500)]
    rows = FitsTableIterableDataset(
        table, batch_size=64, where="ID < 3", cache_layout="blocks"
    )
    assert [int(r["ID"]) for r in rows] == [0, 1, 2]


def test_unstored_columns_fall_back_to_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    path = str(tmp_path / "vla.fits")
    torchfits.table.write(
        path, {"ID": np.arange(5), "VL": [np.arange(i) for i in range(5)]}
    )
    plain = FitsTableDataset(path, return_label=False)
    decoded = FitsTableDataset(path, return_label=False, cache_layout="blocks")
    assert all(_same(plain[i], decoded[i]) for i in range(5))
    only_id = FitsTableDataset(
        path, columns=["ID"], return_label=False, cache_layout="blocks"
    )
    assert [int(r["ID"]) for r in only_id] == list(range(5))
    with pytest.raises(ValueError, match="cache layout"):
        FitsTableDataset(path, cache_layout="zarr")


def test_lazy_where_falls_back_with_the_predicate_columns(table, monkeypatch):
    """A predicate the blocks entry cannot serve decodes the ZTABLE with the
    predicate's columns too (a decoded copy holds only what it decoded)."""
    plain = FitsTableDataset(
        table, return_label=False, lazy=True, columns=["ID"], where="MAG < 18"
    )
    real = _decoded.read_blocks_columns

    def without_mag(path, hdu, names=None, **kwargs):
        return None if names and "MAG" in names else real(path, hdu, names, **kwargs)

    monkeypatch.setattr(_decoded, "read_blocks_columns", without_mag)
    decoded = FitsTableDataset(
        table,
        return_label=False,
        lazy=True,
        columns=["ID"],
        where="MAG < 18",
        cache_layout="blocks",
    )
    assert len(plain) == len(decoded) > 0
    assert all(_same(plain[i], decoded[i]) for i in range(len(plain)))
