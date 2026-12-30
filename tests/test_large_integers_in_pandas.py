"""Integers that float64 does not have, next to missing ones: pandas turns such a column
into float64 wherever it can."""

from __future__ import annotations

import numpy as np
import pytest

import torchfits
from torchfits import table as T

pd = pytest.importorskip("pandas")
fits = pytest.importorskip("astropy.io.fits")

LARGE = 2**53 + 1


def of(path: str, name: str = "ID") -> list:
    return T.read(path)[name].to_pylist()


@pytest.fixture
def table(tmp_path) -> str:
    """The first two rows have a null and small numbers, the others none and large ones."""
    path = str(tmp_path / "t.fits")
    ids = np.array([1, -99, LARGE, LARGE + 2])
    pairs = np.array([[LARGE, 1], [-99, 2], [3, 4], [5, LARGE]])
    lists = np.empty(4, object)
    lists[:] = [np.array(row) for row in ([LARGE], [], [-99, LARGE], [1, 2, 3])]
    columns = [
        fits.Column("ID", "K", null=-99, array=ids),
        fits.Column("V", "2K", null=-99, array=pairs),
        fits.Column("P", "PK()", null=-99, array=lists),
        fits.Column("SMALL", "J", null=-99, array=np.array([1, -99, 3, 4])),
    ]
    fits.BinTableHDU.from_columns(columns).writeto(path)
    return path


def plain(cell):
    """A cell with None for what is missing, and else integers of Python."""
    if isinstance(cell, (list, np.ndarray)):
        return [plain(item) for item in cell]
    return None if cell is None or cell is pd.NA or cell != cell else int(cell)


def test_frames_of_scans_and_batches(table: str) -> None:
    ids = [1, None, LARGE, LARGE + 2]
    batches = list(T.scan(table, hdu=1, batch_size=2))
    for data in (table, T.read(table), T.scan(table, hdu=1, batch_size=2), batches):
        frame = T.to_pandas(data)
        assert plain(list(frame["ID"].astype(object))) == ids
        assert plain(list(frame["V"])) == [[LARGE, 1], [None, 2], [3, 4], [5, LARGE]]
        assert plain(list(frame["P"])) == [[LARGE], [], [None, LARGE], [1, 2, 3]]
        assert plain(list(frame["SMALL"])) == [1, None, 3, 4]
        # Numbers that fit are what pandas always makes of them.
        assert frame["SMALL"].dtype == np.float64


def test_frames_of_a_stream(table: str) -> None:
    found = [
        plain(cell)
        for frame in T.to_pandas(table, hdu=1, stream=True, batch_size=2)
        for cell in frame["ID"].astype(object)
    ]
    assert found == [1, None, LARGE, LARGE + 2]


def test_written_and_read_again(table: str, tmp_path) -> None:
    path = str(tmp_path / "again.fits")
    frame = T.to_pandas(T.scan(table, hdu=1, batch_size=2))[["ID", "SMALL"]]
    torchfits.table.write(path, frame)
    assert of(path) == [1, None, LARGE, LARGE + 2]


def test_an_index_stays_an_index(tmp_path) -> None:
    """One with large integers and nulls became a column as well, and was rounded."""
    pa = pytest.importorskip("pyarrow")
    large = pd.array([2**62 + 1, None, 5], dtype="Int64")
    unsigned = pd.array([2**64 - 1, None, 5], dtype="UInt64")
    letters = pd.MultiIndex.from_arrays([large, list("uvw"), unsigned], names=[*"klm"])
    for index in (pd.Index(large, name="k"), pd.Index(large), letters):
        frame = pd.DataFrame({"X": [1, 2, 3], "ID": unsigned}, index=index)
        back = torchfits.table.to_pandas(pa.Table.from_pandas(frame))
        assert list(back.columns) == ["X", "ID"]
        assert back.index.names == index.names
        for level in range(index.nlevels):
            found = back.index.get_level_values(level)
            expected = index.get_level_values(level)
            assert found.isna().tolist() == expected.isna().tolist()
            assert found.dropna().tolist() == expected.dropna().tolist()
        assert list(map(plain, back["ID"])) == [2**64 - 1, None, 5]
