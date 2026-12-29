"""A null changes neither the values beside it nor becomes a value itself."""

import numpy as np
import pytest

import torchfits
from torchfits import table

NAN = float("nan")


def _change(path, how, value):
    """*value* put into the two rows of the column by *how*; what is there then."""
    if how == "append":
        table.append_rows(path, {"v": value})
        return table.read(path)["v"].to_pylist()[-2:]
    if how == "insert":
        table.insert_rows(path, {"v": value}, row=0)
        return table.read(path)["v"].to_pylist()[:2]
    if how == "replace":
        table.replace_column(path, "v", value)
    else:
        table.update_rows(path, {"v": value}, slice(0, 2), mmap=how == "update mmap")
    return table.read(path)["v"].to_pylist()


HOWS = ["append", "insert", "update", "replace"]


@pytest.mark.parametrize("mmap", ["auto", True, False])
@pytest.mark.parametrize("value", [5, 2**63 + 5, 2**64 - 1])
def test_update_rows_of_a_uint64_column_with_a_null(tmp_path, mmap, value):
    """5 was stored as 2**63 + 5, and the null as a value."""
    path = str(tmp_path / "t.fits")
    schema = {"v": {"tnull": 77}}
    table.write(path, {"v": np.array([1, 2, 3], "u8")}, schema=schema)
    rows = np.ma.MaskedArray(np.array([value, 0], "u8"), mask=[False, True])
    table.update_rows(path, {"v": rows}, slice(1, 3), mmap=mmap)
    assert table.read(path)["v"].to_pylist() == [1, value, None]


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("dtype", ["i1", "u2", "u4", "u8", "i8"])
@pytest.mark.parametrize("given", ["f2", "f4", "f8"])
def test_floats_with_a_nan_in_an_integer_column(tmp_path, how, dtype, given):
    """9.0 beside a NaN was stored as 0 in a uint64 column, and in a uint32 one
    when it was a float32."""
    path = str(tmp_path / "t.fits")
    schema = {"v": {"tnull": 77}}
    table.write(path, {"v": np.array([1, 2], dtype)}, schema=schema)
    assert _change(path, how, np.array([9, NAN], given)) == [9, None]


@pytest.mark.parametrize("dtype", ["u1", "i1", "i2", "u2", "u4", "i8", "u8", "f4"])
def test_a_column_replaced_by_nulls_only(tmp_path, dtype):
    """OverflowError for the columns with an offset, also with tnull=."""
    path = str(tmp_path / "t.fits")
    table.write(path, {"v": np.array([1, 2], dtype)})
    tnull = {} if dtype == "f4" else {"tnull": 77}
    table.replace_column(path, "v", [None, None], **tnull)
    column = table.read(path)["v"]
    assert [x is None or x != x for x in column.to_pylist()] == [True, True]
    assert str(column.type) == {"f4": "float"}.get(dtype, np.dtype(dtype).name)
