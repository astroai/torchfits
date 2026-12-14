"""Complex columns: one rule for their nulls and formats on every writer.

A null cell of a complex column -- a masked element, ``None`` or
``pandas.NA`` among numbers, a NaN of a pandas complex column (how pandas
marks a missing complex value), the NaN of real values written to a complex
format -- is NaN in both parts (``nan+nanj``), on ``table.write``,
``table.writer``, ``torchfits.write``, ``HDUList``, compressed tables, the
column writes and the row mutations. Real values given a complex format are
complex values with a zero imaginary part; complex values given a format
that is not complex raise ``TypeError`` before anything is written.

1.4.0 wrote a masked complex element as its underlying value on every
writer and in the row mutations (which the series still did), refused a list
of complex numbers with ``None`` among them, wrote a complex column given a
real format as two rows per row (``NAXIS2`` doubled, the other columns padded
with zeros), and read the bytes of real values given a complex format as
(real, imaginary) pairs (``[1, 2]`` under ``C``: ``1+2j`` and ``0``). The
series wrote a masked complex element as ``nan+0j`` (its imaginary part reads
back as a value) and ``table.writer`` failed on one with
``ArrowNotImplementedError``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")

import torchfits  # noqa: E402
import torchfits.table as table  # noqa: E402

NULL = [math.nan, math.nan]


def _write(path, data, **kwargs):
    table.write(path, data, overwrite=True, **kwargs)


def _writer(path, data, **kwargs):
    with table.writer(path, overwrite=True, **kwargs) as stream:
        stream.write(data)


def _tf_write(path, data, **kwargs):
    torchfits.write(path, data, overwrite=True, **kwargs)


def _hdulist(path, data, **kwargs):
    assert not kwargs
    torchfits.HDUList([torchfits.TableHDU(data)]).write(path, overwrite=True)


def _compressed(path, data, **kwargs):
    table.write(path, data, overwrite=True, compress=True, **kwargs)


WRITERS = {
    "write": _write,
    "writer": _writer,
    "torchfits.write": _tf_write,
    "HDUList": _hdulist,
    "compressed": _compressed,
}
SCHEMA_WRITERS = {k: WRITERS[k] for k in ("write", "writer", "compressed")}


def _parts(path, name="x"):
    """Each element's [real, imaginary] parts, through the tensor reader."""
    cells = table.read_torch(path)[name].reshape(-1).tolist()
    return [[complex(c).real, complex(c).imag] for c in cells]


def _same(got, expected):
    assert len(got) == len(expected), (got, expected)
    for g, e in zip(got, expected):
        for gv, ev in zip(g, e):
            assert (math.isnan(gv) and math.isnan(ev)) or gv == ev, (got, expected)


def _tform(path, index=1):
    """Column *index*'s TFORM (a compressed table's ZFORM), repeat 1 dropped."""
    header = torchfits.read_header(path, hdu=1)
    tform = header.get(f"ZFORM{index}", header[f"TFORM{index}"])
    return tform[1:] if tform.startswith("1") else tform


# -- nulls in complex columns, on every writer ---------------------------------

MASKED = {
    "complex64": (
        lambda: np.ma.MaskedArray(
            np.array([1 + 2j, 3 + 4j], np.complex64), mask=[False, True]
        ),
        [[1.0, 2.0], NULL],
    ),
    "complex128": (
        lambda: np.ma.MaskedArray(np.array([1 + 2j, 3 + 4j]), mask=[True, False]),
        [NULL, [3.0, 4.0]],
    ),
    "vector": (
        lambda: np.ma.MaskedArray(
            np.array([[1 + 2j, 5j], [3 + 4j, 6j]], np.complex64),
            mask=[[False, True], [False, False]],
        ),
        [[1.0, 2.0], NULL, [3.0, 4.0], [0.0, 6.0]],
    ),
}


@pytest.mark.parametrize("form", MASKED)
@pytest.mark.parametrize("how", WRITERS)
def test_a_masked_complex_element_is_nan_in_both_parts(tmp_path, how, form):
    # 1.4.0 wrote the underlying value; the series nan+0j, and table.writer
    # failed (ArrowNotImplementedError: Unsupported numpy type 14).
    path = str(tmp_path / "t.fits")
    make, expected = MASKED[form]
    WRITERS[how](path, {"x": make(), "k": np.array([7, 8], np.int16)})
    _same(_parts(path), expected)
    assert table.read_torch(path)["k"].tolist() == [7, 8]


LISTS = {
    "None": lambda: [1 + 2j, None],
    "pandas.NA": lambda: [1 + 2j, pd.NA],
    "object array": lambda: np.array([1 + 2j, None], dtype=object),
    "with an int": lambda: [1, 2 + 1j, None],
}


@pytest.mark.parametrize("form", LISTS)
@pytest.mark.parametrize("how", WRITERS)
def test_none_among_complex_numbers_is_a_complex_null(tmp_path, how, form):
    # 1.4.0 and the series refused them ("Dictionary table writes currently
    # require CFITSIO-native column types"), as [1.5, None] is not.
    path = str(tmp_path / "t.fits")
    values = LISTS[form]()
    WRITERS[how](path, {"x": values})
    assert _tform(path) == "M"
    expected = (
        [[1.0, 2.0], NULL] if len(values) == 2 else [[1.0, 0.0], [2.0, 1.0], NULL]
    )
    _same(_parts(path), expected)


@pytest.mark.parametrize("how", ["write", "writer", "torchfits.write", "compressed"])
@pytest.mark.parametrize("container", ["series", "frame"])
def test_a_pandas_complex_null_is_nan_in_both_parts(tmp_path, how, container):
    # pandas stores None in a complex column as nan+0j; that is its null.
    path = str(tmp_path / "t.fits")
    series = pd.Series([1 + 2j, None])
    data = {"x": series} if container == "series" else pd.DataFrame({"x": series})
    WRITERS[how](path, data)
    _same(_parts(path), [[1.0, 2.0], NULL])


@pytest.mark.parametrize("how", WRITERS)
def test_a_complex_nan_value_is_written_as_given(tmp_path, how):
    # A value, not a null: only the null markers become nan+nanj.
    path = str(tmp_path / "t.fits")
    WRITERS[how](path, {"x": np.array([1 + 2j, complex(math.nan, 0.0)])})
    _same(_parts(path), [[1.0, 2.0], [math.nan, 0.0]])


@pytest.mark.parametrize("form", ["masked", "list"])
def test_stream_batches_of_complex_nulls(tmp_path, form):
    path = str(tmp_path / "s.fits")

    def batch():
        if form == "list":
            return [1 + 2j, None]
        return np.ma.MaskedArray(np.array([1 + 2j, 3 + 4j]), mask=[False, True])

    with table.writer(path) as stream:
        stream.write({"x": batch()})
        stream.write({"x": batch()})
    _same(_parts(path), [[1.0, 2.0], NULL] * 2)


# -- complex values and complex formats ----------------------------------------

COMPLEX_VALUES = {
    "array": lambda: np.array([1 + 2j, 3j]),
    "tensor": lambda: torch.tensor([1 + 2j, 3j]),
    "list with None": lambda: [1 + 2j, None],
}


@pytest.mark.parametrize("fmt", ["B", "J", "E", "D", "2E"])
@pytest.mark.parametrize("form", COMPLEX_VALUES)
@pytest.mark.parametrize("how", SCHEMA_WRITERS)
def test_complex_values_under_a_real_format_are_refused(tmp_path, how, form, fmt):
    # 1.4.0 and the series wrote their two parts as two rows (NAXIS2 4 for 2
    # rows, the other columns padded with zeros).
    path = tmp_path / "t.fits"
    with pytest.raises(TypeError, match="'x' holds complex values, which its FITS"):
        SCHEMA_WRITERS[how](
            str(path),
            {"x": COMPLEX_VALUES[form](), "k": np.array([7, 8], np.int16)},
            schema={"x": {"format": fmt}},
        )
    assert not path.exists()


REAL_VALUES = {
    "int list": (lambda: [1, 2], "C", [[1.0, 0.0], [2.0, 0.0]]),
    "int tensor": (lambda: torch.tensor([1, 2]), "M", [[1.0, 0.0], [2.0, 0.0]]),
    "float NaN": (lambda: np.array([1.5, math.nan]), "C", [[1.5, 0.0], NULL]),
    "float None": (lambda: [1.5, None], "M", [[1.5, 0.0], NULL]),
    "masked float32": (
        lambda: np.ma.MaskedArray(np.array([1.5, 2.5], np.float32), mask=[0, 1]),
        "C",
        [[1.5, 0.0], NULL],
    ),
    "vector": (
        lambda: np.array([[1.0, 2.0], [3.0, 4.0]]),
        "2C",
        [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
    ),
}


@pytest.mark.parametrize("form", REAL_VALUES)
@pytest.mark.parametrize("how", SCHEMA_WRITERS)
def test_real_values_under_a_complex_format_are_complex(tmp_path, how, form):
    # Their bytes were read as (real, imaginary) pairs: [1, 2] under C was
    # 1+2j and 0.
    path = str(tmp_path / "t.fits")
    make, fmt, expected = REAL_VALUES[form]
    SCHEMA_WRITERS[how](path, {"x": make()}, schema={"x": {"format": fmt}})
    assert _tform(path) == fmt
    _same(_parts(path), expected)


# -- column writes and row mutations -------------------------------------------


def _base(path):
    table.write(
        path,
        {
            "x": np.array([5 + 5j, 6 + 6j], np.complex64),
            "j": np.array([1, 2], np.int32),
        },
        overwrite=True,
    )


NULL_FORMS = {
    "masked": lambda: np.ma.MaskedArray(np.array([1 + 2j, 3 + 4j]), mask=[0, 1]),
    "None": lambda: [1 + 2j, None],
    "pandas.NA": lambda: [1 + 2j, pd.NA],
    "pandas": lambda: pd.Series([1 + 2j, None]),
    "float NaN": lambda: np.array([1.0, math.nan]),
    "float tensor NaN": lambda: torch.tensor([1.0, math.nan]),
}
NULL_EXPECTED = {
    "float NaN": [[1.0, 0.0], NULL],
    "float tensor NaN": [[1.0, 0.0], NULL],
}


@pytest.mark.parametrize(
    "op",
    ["update_rows", "append_rows", "insert_rows", "replace_column", "insert_column"],
)
@pytest.mark.parametrize("form", NULL_FORMS)
def test_column_writes_and_mutations_write_complex_nulls(tmp_path, form, op):
    # The row mutations wrote a masked element as its underlying value
    # (3+4j here), raised TypeError for pandas.NA ("must be real number")
    # and for a real tensor ("must be complex"), and wrote a real NaN as
    # nan+0j; the column writes wrote a masked element as nan+0j.
    path = str(tmp_path / "t.fits")
    _base(path)
    values = NULL_FORMS[form]()
    expected = NULL_EXPECTED.get(form, [[1.0, 2.0], NULL])
    name = "x"
    if op == "update_rows":
        table.update_rows(path, {"x": values}, row_slice=(0, 2))
    elif op == "append_rows":
        table.append_rows(path, {"x": values, "j": np.array([3, 4], np.int32)})
    elif op == "insert_rows":
        table.insert_rows(path, {"x": values, "j": np.array([3, 4], np.int32)}, row=0)
    elif op == "replace_column":
        table.replace_column(path, "x", values)
    else:
        table.insert_column(path, "y", values, format="C")
        name = "y"
    parts = _parts(path, name)
    if op == "append_rows":
        parts = parts[2:]
    elif op == "insert_rows":
        parts = parts[:2]
    _same(parts, expected)


def test_insert_column_of_complex_numbers_with_none_takes_their_type(tmp_path):
    # Refused: "Object/VLA columns require explicit schema['format']".
    path = str(tmp_path / "t.fits")
    _base(path)
    table.insert_column(path, "y", [1 + 2j, None])
    assert _tform(path, 3) == "M"
    _same(_parts(path, "y"), [[1.0, 2.0], NULL])


@pytest.mark.parametrize("op", ["update_rows", "append_rows", "replace_column"])
def test_complex_values_into_a_real_column_are_refused(tmp_path, op):
    path = str(tmp_path / "t.fits")
    _base(path)
    with pytest.raises(TypeError, match="'j' holds complex values, which its FITS"):
        if op == "update_rows":
            table.update_rows(path, {"j": [1 + 2j, None]}, row_slice=(0, 2))
        elif op == "append_rows":
            table.append_rows(path, {"x": [1j], "j": np.array([1j])})
        else:
            table.replace_column(path, "j", np.array([1 + 2j, 3j]))
    assert table.read_torch(path)["j"].tolist() == [1, 2]


@pytest.mark.parametrize("op", ["append_rows", "insert_rows"])
def test_an_omitted_complex_column_gets_complex_nulls(tmp_path, op):
    path = str(tmp_path / "t.fits")
    _base(path)
    if op == "append_rows":
        table.append_rows(path, {"j": np.array([3], np.int32)})
        _same(_parts(path)[2:], [NULL])
    else:
        table.insert_rows(path, {"j": np.array([3], np.int32)}, row=0)
        _same(_parts(path)[:1], [NULL])
