"""FN-9: nulls in vector / N-D Arrow cells keep the fixed TFORM on write."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

import torchfits

T = torchfits.table


def _write(tmp_path, column, **kwargs):
    path = str(tmp_path / "nulls.fits")
    T.write(path, pa.table({"c": column}), overwrite=True, **kwargs)
    return path, torchfits.read_header(path, 1)


@pytest.mark.parametrize(
    ("typ", "tform", "tnull"),
    [
        (pa.int16(), "3I", -32768),
        (pa.int32(), "3J", -(2**31)),
        (pa.int64(), "3K", -(2**63)),
        (pa.uint8(), "3B", 255),
        (pa.uint16(), "3I", 32767),  # stored: 65535 - TZERO
    ],
)
def test_integer_vector_nulls_use_tnull(tmp_path, typ, tform, tnull):
    column = pa.array([[1, None, 3], None, [4, 5, 6]], type=pa.list_(typ, 3))
    path, hdr = _write(tmp_path, column)
    assert hdr["TFORM1"] == tform and hdr["TNULL1"] == tnull
    assert T.read(path)["c"].to_pylist() == [
        [1, None, 3],
        [None, None, None],  # FITS nulls are per element
        [4, 5, 6],
    ]


def test_float_vector_nulls_are_nan(tmp_path):
    column = pa.array([[1.5, None], None], type=pa.list_(pa.float32(), 2))
    path, hdr = _write(tmp_path, column)
    assert hdr["TFORM1"] == "2E" and "TNULL1" not in hdr
    got = T.read_torch(path)["c"].numpy()
    assert got[0, 0] == 1.5 and np.isnan(got[0, 1]) and np.isnan(got[1]).all()


def test_nd_cells_with_nulls_keep_tform_and_tdim(tmp_path):
    column = pa.array(
        [[[1, None], [3, 4]], [[5, 6], [7, 8]]],
        type=pa.list_(pa.list_(pa.int32(), 2), 2),
    )
    path, hdr = _write(tmp_path, column)
    assert (hdr["TFORM1"], hdr["TDIM1"]) == ("4J", "(2,2)")
    table = T.read(path, shape_cells=True)
    assert table["c"].to_pylist() == [[[1, None], [3, 4]], [[5, 6], [7, 8]]]
    # Round trip: the nulls come back and the layout is unchanged.
    out = str(tmp_path / "rt.fits")
    T.write(out, table, overwrite=True)
    rt = torchfits.read_header(out, 1)
    assert (rt["TFORM1"], rt["TDIM1"]) == ("4J", "(2,2)")
    assert T.read(out, shape_cells=True)["c"].to_pylist() == table["c"].to_pylist()


def test_schema_tnull_is_used_and_checked(tmp_path):
    column = pa.array([[1, None], [3, 4]], type=pa.list_(pa.int32(), 2))
    path, hdr = _write(tmp_path, column, schema={"c": {"tnull": -1}})
    assert hdr["TNULL1"] == -1
    assert T.read(path)["c"].to_pylist() == [[1, None], [3, 4]]
    with pytest.raises(ValueError, match="TNULL 3"):
        _write(tmp_path, column, schema={"c": {"tnull": 3}})


def test_sentinel_avoids_values_the_column_holds(tmp_path):
    column = pa.array([[-128, 127], [None, 0]], type=pa.list_(pa.int8(), 2))
    path, hdr = _write(tmp_path, column)
    assert T.read(path)["c"].to_pylist() == [[-128, 127], [None, 0]]
