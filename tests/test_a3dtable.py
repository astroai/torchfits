"""FN-6: legacy XTENSION='A3DTABLE' (and '3DTABLE') HDUs read as BINTABLE."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import torchfits
import torchfits.table as T


@pytest.fixture(params=["A3DTABLE", "3DTABLE "])
def legacy(tmp_path, request):
    bintable = tmp_path / "bintable.fits"
    T.write(
        str(bintable),
        {
            "ID": np.arange(6, dtype=np.int32),
            "VEC": np.arange(18, dtype=np.float32).reshape(6, 3),
            "NAME": np.array(["a", "bb", "ccc", "d", "ee", "fff"]),
        },
        overwrite=True,
    )
    blob = bintable.read_bytes()
    assert blob.count(b"XTENSION= 'BINTABLE'") == 1
    path = tmp_path / "legacy.fits"
    path.write_bytes(
        blob.replace(b"XTENSION= 'BINTABLE'", f"XTENSION= '{request.param}'".encode())
    )
    return bintable, path


def test_type_and_metadata(legacy):
    _ref, path = legacy
    assert torchfits.read_hdu_type(str(path), 1) == "BINARY_TABLE"
    assert torchfits.read_colnames(str(path), 1) == ["ID", "VEC", "NAME"]
    assert torchfits.read_nrows(str(path), 1) == 6
    with torchfits.open(str(path)) as hdul:
        assert type(hdul[1]).__name__ in {"TableHDU", "TableHDURef"}
        assert hdul._is_table_hdu(hdul[1])  # noqa: SLF001
        assert hdul[1].to_arrow().equals(T.read(str(legacy[0]), hdu=1))


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"columns": ["VEC"]}, {"where": "ID > 2"}, {"row_slice": (1, 4)}],
)
def test_table_reads_match_bintable(legacy, kwargs):
    ref, path = legacy
    assert T.read(str(path), hdu=1, **kwargs).equals(T.read(str(ref), hdu=1, **kwargs))
    got = T.read_torch(str(path), hdu=1, columns=["ID", "VEC"])
    want = T.read_torch(str(ref), hdu=1, columns=["ID", "VEC"])
    for name in ("ID", "VEC"):
        assert np.array_equal(got[name].numpy(), want[name].numpy())
    batches = list(T.scan(str(path), hdu=1, batch_size=4))
    assert sum(b.num_rows for b in batches) == 6


def test_cli_info_lists_a_table(legacy):
    _ref, path = legacy
    out = subprocess.run(
        [sys.executable, "-m", "torchfits.cli", "info", "--json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    records = json.loads(out)
    records = records if isinstance(records, list) else records["hdus"]
    assert records[1]["type"] == "TABLE"
