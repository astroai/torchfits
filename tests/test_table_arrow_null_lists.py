"""An Arrow list column whose every cell is null keeps its element type.

``to_numpy`` gives ``[None, ...]`` for such a column, from which the writer
could not tell the element type: it wrote a character column ('1A' cells of
''), and a stream whose first batch held only null cells then refused the
next batch's numbers with ``RuntimeError: std::bad_cast``.
"""

import pytest

import torchfits
from torchfits import table

pa = pytest.importorskip("pyarrow")

ELEMENT_TYPES = [
    (pa.float64(), "D", [1.5, -2.5]),
    (pa.int16(), "I", [-3, 7]),
    (pa.uint16(), "I", [65535, 1]),
    (pa.bool_(), "L", [True, False]),
]


@pytest.mark.parametrize("element, code, values", ELEMENT_TYPES)
def test_all_null_arrow_list_column_is_variable_length(tmp_path, element, code, values):
    path = str(tmp_path / "t.fits")
    table.write(path, pa.table({"V": pa.array([None, None], pa.list_(element))}))

    assert torchfits.read_header(path, 1)["TFORM1"].startswith(f"1P{code}")
    assert table.read(path)["V"].to_pylist() == [[], []]
    table.append_rows(path, {"V": [values]})
    assert table.read(path)["V"].to_pylist() == [[], [], values]


@pytest.mark.parametrize("element, code, values", ELEMENT_TYPES)
def test_stream_takes_values_after_a_batch_of_null_lists(
    tmp_path, element, code, values
):
    path = str(tmp_path / "s.fits")
    with table.writer(path) as w:
        w.write(pa.table({"V": pa.array([None, None], pa.list_(element))}))
        w.write(pa.table({"V": pa.array([values, None], pa.list_(element))}))

    assert torchfits.read_header(path, 1)["TFORM1"].startswith(f"1P{code}")
    assert table.read(path)["V"].to_pylist() == [[], [], values, []]
