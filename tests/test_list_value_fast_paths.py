"""Python lists of values are typed in one pass in C, with the results the
per-value loops give.

A list of 1M numbers was converted to an array six times by replace_column
and scanned by three Python loops per write (8-17x slower than 1.4.0 for
append_rows and replace_column given lists).
"""

import numpy as np
import pytest

import torchfits

from torchfits._io_engine._write_helpers import null_marked_column, value_kind
from torchfits._table._mutation_coerce import _exact_int_list

NAN = float("nan")


def test_a_list_of_numbers_is_converted_once():
    out = _exact_int_list([1, 2, 3])
    assert isinstance(out, np.ndarray) and out.dtype == np.int64
    assert _exact_int_list([1.5, 2]).dtype == np.float64
    assert _exact_int_list([True, False]).dtype == np.bool_
    assert _exact_int_list([2**64 - 1, 1]).dtype == np.uint64
    assert _exact_int_list(["a", "b"]) == ["a", "b"]
    assert _exact_int_list([1, None]) == [1, None]


@pytest.mark.parametrize("scalar", [np.uint16, np.int8, np.float32])
@pytest.mark.parametrize("fmt", ["C", "E", "D", "J"])
def test_replace_column_types_numpy_scalars_as_their_numbers(tmp_path, scalar, fmt):
    # A list goes into the column it replaces as a list of its Python
    # numbers does: a list of np.uint16 was taken as a uint16 array, stored
    # as 1I under TZERO = 32768 in place of a C column, and it put that
    # TZERO on an E, D or J column (which then read back as floats).
    import shutil

    src = str(tmp_path / "src.fits")
    dtype = {"C": np.complex64, "E": np.float32, "D": np.float64, "J": np.int32}[fmt]
    torchfits.table.write(src, {"x": np.array([7, 8, 9], dtype=dtype)})
    scalars = [scalar(v) for v in (1, 2, 3)]
    results = []
    for k, values in enumerate((scalars, [v.item() for v in scalars])):
        path = str(tmp_path / f"r{k}.fits")
        shutil.copy(src, path)
        torchfits.table.replace_column(path, "x", values)
        hdr = torchfits.read_header(path, 1)
        cards = {key: hdr[key] for key in ("TFORM1", "TSCAL1", "TZERO1") if key in hdr}
        column = torchfits.table.read_torch(path, hdu=1)["x"]
        results.append((cards, column.dtype, column.tolist()))
    assert results[0] == results[1]
    assert results[0][0]["TFORM1"].endswith(fmt)


@pytest.mark.parametrize(
    "value, kind",
    [
        ([1.0, 2.0], "number"),
        ([NAN, NAN], None),  # nulls only
        ([NAN, True], "bool"),  # a NaN is a null, of no kind
        ([1, True], "number"),
        ([1, 2.5], "number"),
        ([1 + 2j, 1.0], "complex"),
        (["a", 1], "text"),
        ([[1], 2], "cells"),
        ([None, True], "bool"),
        ([], None),
        ([np.float32(1)], "number"),
        ([b"a", "b"], "text"),
    ],
)
def test_the_kind_of_a_list(value, kind):
    assert value_kind(value) == kind


@pytest.mark.parametrize(
    "value", [[1, 2], [1.5, NAN], ["a", "b"], [b"a"], [True, False], [1, "a"]]
)
def test_a_list_without_null_marks_comes_back_as_given(value):
    assert null_marked_column(value) is value


@pytest.mark.parametrize(
    "value, mask",
    [
        ([1, None, 3], [False, True, False]),
        ([1.5, None], [False, True]),
        (["a", NAN], [False, True]),  # a NaN among strings is a null
        (["a", None], [False, True]),
    ],
)
def test_null_marks_are_found(value, mask):
    out = null_marked_column(value)
    assert np.ma.isMaskedArray(out)
    assert np.ma.getmaskarray(out).tolist() == mask


@pytest.mark.parametrize(
    "write",
    [
        lambda p, d: torchfits.table.write(p, d, overwrite=True),
        lambda p, d: torchfits.table.write(
            p, d, schema={"s": {"format": "10A"}}, overwrite=True
        ),
        lambda p, d: torchfits.write(p, d, overwrite=True),
        lambda p, d: torchfits.HDUList(
            [torchfits.TensorHDU(), torchfits.TableHDU(d)]
        ).write(p, overwrite=True),
    ],
    ids=["table.write", "schema", "torchfits.write", "HDUList"],
)
def test_a_string_column_is_not_checked_cell_by_cell(tmp_path, monkeypatch, write):
    # Whether an object column of strings holds a null, a boolean or an array
    # cell is told by the set of its cells' types: checked cell by cell, a
    # million-row string column took 0.5 s to 1.4 s to write, as in 1.4.0,
    # and takes 0.15 s to 0.3 s.
    from torchfits._io_engine import _write_helpers as helpers

    calls = {"n": 0}

    def counted(function):
        def wrapper(*args, **kwargs):
            calls["n"] += 1
            return function(*args, **kwargs)

        return wrapper

    for name in ("_is_null", "_decode_col_string", "_vla_item_signature"):
        monkeypatch.setattr(helpers, name, counted(getattr(helpers, name)))
    words = np.array([f"w{i:05d}" for i in range(2000)], dtype=object)
    path = str(tmp_path / "s.fits")
    write(path, {"s": words})
    assert calls["n"] == 0
    assert torchfits.table.read(path, hdu=1)["s"].to_pylist() == words.tolist()
