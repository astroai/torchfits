"""``table.scanner(path, columns=[...])`` reads the projection alone.

The scanner streamed every column of the table and projected each batch
afterwards: a column ``columns=`` leaves out was still read, so a complex
column (which the Arrow readers refuse) failed the scan that ``read`` and
``scan`` with the same ``columns=`` serve.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits
from torchfits._table import read as table_read

pc = pytest.importorskip("pyarrow.compute")


@pytest.fixture()
def table(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(
        path,
        {"a": np.arange(4.0), "b": np.arange(4) * 10, "z": np.arange(4) * (1 + 1j)},
    )
    return path


def test_scanner_skips_a_column_left_out(table):
    got = torchfits.table.scanner(table, columns=["a"]).to_table().to_pydict()
    assert got == {"a": [0.0, 1.0, 2.0, 3.0]}


def test_scanner_hands_the_projection_to_the_reader(table, monkeypatch):
    seen = {}
    real = table_read.reader

    def spy(path, **kwargs):
        seen.update(kwargs)
        return real(path, **kwargs)

    monkeypatch.setattr(table_read, "reader", spy)
    torchfits.table.scanner(table, columns=["a", "b"]).to_table()
    assert seen["columns"] == ["a", "b"]


def test_a_filter_on_another_column_still_applies(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"a": np.arange(4.0), "b": np.arange(4) * 10})
    scan = torchfits.table.scanner(path, columns=["a"], filter=pc.field("b") > 15)
    assert scan.to_table().to_pydict() == {"a": [2.0, 3.0]}
