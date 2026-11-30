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


def test_streaming_writer_keeps_the_fixed_layout_for_vector_nulls(tmp_path):
    """FN-9 on the streaming path: vector cells with nulls in any batch keep
    the fixed TFORM, as the one-shot writer does (NaN for floats, a TNULL
    for integers)."""
    import pyarrow as pa

    import torchfits

    floats = pa.array([[1.0, 2.0], None, [3.0, None]], type=pa.list_(pa.float32(), 2))
    ints = pa.array([[1, None], [3, 4], None], type=pa.list_(pa.int32(), 2))
    table = pa.table({"v": floats, "i": ints})
    stream = str(tmp_path / "stream.fits")
    with torchfits.table.writer(stream) as w:
        for batch in table.to_batches(max_chunksize=1):
            w.write(batch)
    oneshot = str(tmp_path / "oneshot.fits")
    torchfits.table.write(oneshot, table)
    for path in (stream, oneshot):
        header = torchfits.read_header(path, 1)
        assert (header["TFORM1"], header["TFORM2"]) == ("2E", "2J")
        back = torchfits.table.read(path)
        v = back.column("v").to_pylist()
        assert v[0] == [1.0, 2.0] and all(x != x for x in v[1]) and v[2][1] != v[2][1]
        assert back.column("i").to_pylist() == [[1, None], [3, 4], [None, None]]
    assert (
        torchfits.read_header(stream, 1)["TNULL2"]
        == torchfits.read_header(oneshot, 1)["TNULL2"]
    )


def test_streaming_writer_vector_int_nulls_need_a_tnull_after_the_first_batch(
    tmp_path,
):
    import pyarrow as pa

    import torchfits

    first = pa.table({"i": pa.array([[1, 2]], type=pa.list_(pa.int16(), 2))})
    later = pa.table({"i": pa.array([[3, None]], type=pa.list_(pa.int16(), 2))})
    path = str(tmp_path / "late.fits")
    with pytest.raises(ValueError, match="no TNULL"):
        with torchfits.table.writer(path) as w:
            w.write(first)
            w.write(later)
    assert not (tmp_path / "late.fits").exists()
    with torchfits.table.writer(path, schema={"i": {"tnull": -99}}) as w:
        w.write(first)
        w.write(later)
    assert torchfits.read_header(path, 1)["TNULL1"] == -99
    assert torchfits.table.read(path).column("i").to_pylist() == [[1, 2], [3, None]]
    # A later batch holding the TNULL the writer chose would read back as null.
    nulls = pa.table({"i": pa.array([[None, 1]], type=pa.list_(pa.int16(), 2))})
    with pytest.raises(ValueError, match="TNULL"):
        with torchfits.table.writer(str(tmp_path / "hit.fits")) as w:
            w.write(nulls)
            w.write(
                pa.table({"i": pa.array([[-32768, 0]], type=pa.list_(pa.int16(), 2))})
            )


def _data_unit(path: str, nbytes: int) -> bytes:
    with open(path, "rb") as handle:
        raw = handle.read()
    end = raw.index(b"END" + b" " * 77, 2880)
    start = (end // 2880 + 1) * 2880
    return raw[start : start + nbytes]


@pytest.mark.parametrize(
    ("column", "expected", "stored"),
    [
        (pa.array([True, None, False]), [True, False, False], b"T\0F"),
        (
            pa.array([[True, False], None, [True, True]], type=pa.list_(pa.bool_(), 2)),
            [[True, False], [False, False], [True, True]],
            b"TF\0\0TT",
        ),
        (
            pa.array(
                [[True, None], [False, True], [True, True]],
                type=pa.list_(pa.bool_(), 2),
            ),
            [[True, False], [False, True], [True, True]],
            b"T\0FTTT",
        ),
    ],
    ids=["scalar", "null-cell", "null-element"],
)
def test_boolean_nulls_are_written_as_fits_logical_nulls(
    tmp_path, column, expected, stored
):
    """Boolean nulls are stored as the FITS logical null (byte 0, CFITSIO's
    fits_write_colnull) by both writers, in the fixed TFORM, and read back
    as False -- what astropy and fitsio return for them too."""
    table = pa.table({"FLAG": column})
    for name, write in (
        ("oneshot", lambda p: T.write(p, table)),
        ("stream", lambda p: T.write(p, iter(table.to_batches(max_chunksize=1)))),
    ):
        path = str(tmp_path / f"{name}.fits")
        write(path)
        assert torchfits.read_header(path, 1)["TFORM1"].endswith("L")
        assert T.read(path).column("FLAG").to_pylist() == expected
        assert _data_unit(path, len(stored)) == stored, name


def test_boolean_nulls_from_pandas_and_column_lists(tmp_path):
    pd = pytest.importorskip("pandas")
    for data in (
        pd.DataFrame({"FLAG": pd.array([True, None], dtype="boolean")}),
        {"FLAG": [True, None]},
    ):
        path = str(tmp_path / "f.fits")
        T.write(path, data, overwrite=True)
        assert T.read(path).column("FLAG").to_pylist() == [True, False]
        assert _data_unit(path, 2) == b"T\0"


def test_row_mutations_write_boolean_nulls_as_logical_nulls(tmp_path):
    path = str(tmp_path / "m.fits")
    T.write(path, {"FLAG": np.array([True, False])})
    T.append_rows(path, {"FLAG": [None, True]})
    T.update_rows(path, {"FLAG": [None]}, row_slice=(1, 2))
    assert T.read(path).column("FLAG").to_pylist() == [True, False, False, True]
    assert _data_unit(path, 4) == b"T\0\0T"


@pytest.mark.parametrize(
    "column",
    [
        pa.array(
            [[[True, None], [False, True]]], type=pa.list_(pa.list_(pa.bool_(), 2), 2)
        ),
        pa.array([[True, None], [False, True, True]], type=pa.list_(pa.bool_())),
    ],
    ids=["nested-fixed", "variable-length"],
)
def test_boolean_nulls_in_other_shapes_are_refused_by_name(tmp_path, column):
    """Only scalar and flat fixed-width logical columns carry nulls; nested or
    variable-length ones are refused, never written as an all-null column."""
    path = str(tmp_path / "refused.fits")
    with pytest.raises(ValueError, match="'FLAG'"):
        T.write(path, pa.table({"FLAG": column}))
    with pytest.raises(ValueError, match="'FLAG'"):
        T.write(path, {"FLAG": [[True, None], [False, True, True]]}, overwrite=True)


def test_an_all_null_boolean_vector_column_keeps_its_width(tmp_path):
    path = str(tmp_path / "allnull.fits")
    T.write(
        path,
        pa.table(
            {"FLAG": pa.array([None, [None, None]], type=pa.list_(pa.bool_(), 2))}
        ),
    )
    assert torchfits.read_header(path, 1)["TFORM1"] == "2L"
    assert _data_unit(path, 4) == b"\0\0\0\0"


def test_boolean_nulls_into_a_non_logical_column_are_refused(tmp_path):
    path = str(tmp_path / "int.fits")
    T.write(path, {"X": np.array([5, 6], dtype=np.int32)})
    with pytest.raises(TypeError, match="'X'"):
        T.update_rows(path, {"X": [True, None]}, row_slice=(0, 2))
    with pytest.raises(TypeError, match="'X'"):
        T.append_rows(path, {"X": [None, True]})
