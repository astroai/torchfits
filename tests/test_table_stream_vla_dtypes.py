"""A stream's later batches of variable-length cells are judged cell by cell
against the dtype the first batch laid the column out with."""

import numpy as np
import pytest

import torchfits.table as table


def _stream(path, *batches, **kwargs):
    with table.writer(path, **kwargs) as w:
        for batch in batches:
            w.write({"V": batch})


def _cells(path):
    return [c.tolist() for c in table.read_torch(path)["V"]]


def test_stream_takes_later_batches_of_empty_cells(tmp_path):
    # np.array([]) and [] are float64 to numpy: a float32 column refused
    # them with a TypeError, though an empty cell has nothing to lose.
    path = str(tmp_path / "s.fits")
    first = [np.array([1.0], np.float32)]
    _stream(path, first, [[]], [np.array([]), None])
    assert _cells(path) == [[1.0], [], [], []]


@pytest.mark.parametrize(
    "first, later",
    [
        (np.array([1], np.int16), np.array([2.5])),
        (np.array([1.0], np.float32), np.array([1.0000001])),
        (np.array([1], np.int8), np.array([300], np.int16)),
    ],
    ids=["float64 into int16", "float64 into float32", "int16 into int8"],
)
def test_stream_judges_every_cell_of_a_batch(tmp_path, first, later):
    # Only the batch's first non-empty cell was judged: 2.5 after an int16
    # cell was stored as 2 in the int16 column.
    path = tmp_path / "s.fits"
    with pytest.raises(TypeError, match="'V'.*cannot be stored"):
        _stream(str(path), [first], [first, later])
    assert not path.exists()
