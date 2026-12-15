"""Row edits take read-only arrays.

``append_rows`` / ``insert_rows`` / ``update_rows`` handed a read-only numpy
array (an Arrow column's ``to_numpy`` view, a ``np.frombuffer`` array) to the
native writers, which refused it with ``RuntimeError: std::bad_cast``. Every
numeric column of an Arrow table payload hit it.
"""

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits.table as table


def _ro(values):
    arr = np.array(values)
    arr.flags.writeable = False
    return arr


def _table(path):
    table.write(
        path,
        {
            "K": np.array([1, 2], np.int16),
            "V": [np.array([1.0, 2.0], np.float32), np.array([3.0], np.float32)],
            "C": np.array([1 + 2j, 3 + 4j], np.complex64),
        },
        overwrite=True,
    )


PAYLOADS = {
    "numeric": ({"K": _ro(np.array([7], np.int16))}, "K", [7]),
    "variable-length": ({"V": [_ro(np.array([5.0, 6.0], np.float32))]}, "V", None),
    "complex": ({"C": _ro(np.array([5 + 6j], np.complex64))}, "C", [5 + 6j]),
}

EDITS = {
    "append_rows": (lambda p, rows: table.append_rows(p, rows), -1),
    "insert_rows": (lambda p, rows: table.insert_rows(p, rows, row=0), 0),
    "update_rows": (lambda p, rows: table.update_rows(p, rows, slice(1, 2)), 1),
    "update_rows mmap=False": (
        lambda p, rows: table.update_rows(p, rows, slice(1, 2), mmap=False),
        1,
    ),
}


@pytest.mark.parametrize("edit", list(EDITS))
@pytest.mark.parametrize("kind", list(PAYLOADS))
def test_row_edits_take_read_only_arrays(tmp_path, edit, kind):
    path = str(tmp_path / "t.fits")
    _table(path)
    rows, name, expected = PAYLOADS[kind]
    run, row = EDITS[edit]
    run(path, rows)
    got = table.read_torch(path)[name][row]
    if kind == "variable-length":
        assert got.tolist() == [5.0, 6.0]
    else:
        assert got.tolist() == expected[0]


def test_append_rows_takes_an_arrow_table(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"K": np.array([1], np.int16)}, overwrite=True)
    table.append_rows(path, pa.table({"K": pa.array([7, 8], pa.int16())}))
    assert torch.equal(
        table.read_torch(path)["K"], torch.tensor([1, 7, 8], dtype=torch.int16)
    )
