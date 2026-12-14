"""int8 and unsigned values in a scaled column are its stored integers.

A column the caller scales -- ``bscale`` other than 1, or a ``bzero`` that is
no integer, in ``schema=``, ``tscal=`` / ``tzero=`` of ``insert_column`` and
``replace_column`` -- holds the values as given, whatever their dtype, and
reads back as ``value * TSCAL + TZERO``. An int8 or unsigned array was
shifted by its offset convention (or by the caller's TZERO) first, which the
TSCAL then multiplied: ``uint16 [100, 1]`` under ``bscale = 2`` read back as
``[-32568, -32766]``, and float or variable-length TFORMs failed outright.
1.4.0 had all of them. An integral ``bzero`` alone is still the offset of
such a column: it stores ``value - TZERO``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits.table as table

fits = pytest.importorskip("astropy.io.fits")

VALUES = [100, 1]


def _cards(path, name, hdu=1):
    with fits.open(path) as hdul:
        header = hdul[hdu].header
        names = [header.get(f"TTYPE{i}") for i in range(1, header["TFIELDS"] + 1)]
        i = names.index(name) + 1
        return header[f"TFORM{i}"], header.get(f"TSCAL{i}"), header.get(f"TZERO{i}")


@pytest.mark.parametrize(
    ("dtype", "code"),
    [(np.int8, "I"), (np.uint16, "J"), (np.uint32, "K"), (np.uint64, "K")],
)
@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({"bscale": 2.0}, [200.0, 2.0]),
        ({"format": "J", "bscale": 2.0}, [200.0, 2.0]),
        ({"format": "I", "bscale": 2.0, "bzero": 3}, [203.0, 5.0]),
        ({"format": "E", "bscale": 2.0}, [200.0, 2.0]),
        ({"bzero": 10.5}, [110.5, 11.5]),
    ],
    ids=["bscale", "J-bscale", "I-bscale-bzero", "E-bscale", "fractional-bzero"],
)
def test_table_write_stores_the_values(tmp_path, dtype, code, meta, expected):
    path = str(tmp_path / "t.fits")
    table.write(path, {"b": np.array(VALUES, dtype=dtype)}, schema={"b": meta})
    assert table.read(path).to_pydict()["b"] == expected
    tform, tscal, tzero = _cards(path, "b")
    assert tform.lstrip("1") == meta.get("format", code)
    assert (tscal, tzero) == (meta.get("bscale"), meta.get("bzero"))
    if tform.endswith("K") and tzero is not None:
        return  # astropy reads no K column under such a TZERO (see the docs)
    with fits.open(path) as hdul:
        assert hdul[1].data["b"].tolist() == expected


def test_a_tensor_and_a_vector_column_store_their_values(tmp_path):
    path = str(tmp_path / "t.fits")
    data = {
        "t": torch.tensor(VALUES, dtype=torch.uint16),
        "v": np.array([[100, 1], [2, 3]], dtype=np.uint16),
    }
    table.write(path, data, schema={"t": {"bscale": 2.0}, "v": {"bscale": 2.0}})
    got = table.read(path).to_pydict()
    assert got["t"] == [200.0, 2.0]
    assert got["v"] == [[200.0, 2.0], [4.0, 6.0]]
    assert _cards(path, "v")[0] == "2J"


def test_variable_length_cells_store_their_values(tmp_path):
    path = str(tmp_path / "t.fits")
    cells = [np.array(VALUES, dtype=np.uint16), np.array([5], dtype=np.uint16)]
    table.write(path, {"b": cells}, schema={"b": {"bscale": 2.0}})
    assert table.read(path).to_pydict()["b"] == [[200.0, 2.0], [10.0]]
    assert _cards(path, "b")[0].startswith("1PJ")


def test_null_cells_stay_null(tmp_path):
    path = str(tmp_path / "t.fits")
    masked = np.ma.masked_array(np.array(VALUES, dtype=np.uint16), [False, True])
    table.write(path, {"b": masked}, schema={"b": {"format": "J", "bscale": 2.0}})
    assert table.read(path).to_pydict()["b"] == [200.0, None]


@pytest.mark.parametrize(
    ("values", "meta"),
    [
        (np.array([40000, 1], dtype=np.uint16), {"format": "I", "bscale": 2.0}),
        (np.array([2**63, 1], dtype=np.uint64), {"bscale": 2.0}),
        (np.array([-1, 1], dtype=np.int8), {"format": "B", "bscale": 2.0}),
    ],
    ids=["uint16-I", "uint64-K", "int8-B"],
)
def test_a_value_its_tform_cannot_hold_is_refused(tmp_path, values, meta):
    path = str(tmp_path / "t.fits")
    with pytest.raises(ValueError, match=r"column 'b': values \[.*\] do not fit TFORM"):
        table.write(path, {"b": values}, schema={"b": meta})


@pytest.mark.parametrize(
    ("meta", "tform"),
    [({"format": "J", "bzero": 5}, "J"), ({"format": "I", "bzero": 32768}, "I")],
)
def test_an_integral_bzero_alone_is_still_the_offset(tmp_path, meta, tform):
    path = str(tmp_path / "t.fits")
    table.write(path, {"b": np.array(VALUES, dtype=np.uint16)}, schema={"b": meta})
    assert table.read(path).to_pydict()["b"] == VALUES
    assert _cards(path, "b")[0] == tform


def test_table_writer_stores_the_values(tmp_path):
    path = str(tmp_path / "t.fits")
    values = np.array(VALUES, dtype=np.uint16)
    with table.writer(path, schema={"b": {"bscale": 2.0}}) as out:
        out.write({"b": values})
        out.write({"b": values[::-1].copy()})
    assert table.read(path).to_pydict()["b"] == [200.0, 2.0, 2.0, 200.0]
    assert _cards(path, "b")[:2] == ("J", 2.0)


@pytest.mark.parametrize(
    ("kwargs", "expected", "tform"),
    [
        ({"tscal": 2.0}, [200.0, 2.0], "J"),
        ({"format": "I", "tscal": 2.0, "tzero": 3}, [203.0, 5.0], "I"),
        ({"format": "J", "tzero": 10.5}, [110.5, 11.5], "J"),
    ],
    ids=["tscal", "I-tscal-tzero", "J-fractional-tzero"],
)
@pytest.mark.parametrize("op", ["insert", "replace"])
def test_column_writes_store_the_values(tmp_path, op, kwargs, expected, tform):
    path = str(tmp_path / "t.fits")
    values = np.array(VALUES, dtype=np.uint16)
    table.write(path, {"a": np.array([1, 2], dtype=np.int32)})
    if op == "insert":
        table.insert_column(path, "b", values, **kwargs)
        name = "b"
    else:
        table.replace_column(path, "a", values, **{"format": tform, **kwargs})
        name = "a"
    assert table.read(path).to_pydict()[name] == expected
    assert _cards(path, name)[0].lstrip("1") == tform


def test_insert_column_infers_the_code_table_write_takes(tmp_path):
    # Without format=, scaled uint16 takes J, as in table.write: I (its
    # offset convention's code) does not hold 40000.
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": np.array([1, 2], dtype=np.int32)})
    values = np.array([40000, 1], dtype=np.uint16)
    table.insert_column(path, "b", values, tscal=2.0)
    assert table.read(path).to_pydict()["b"] == [80000.0, 2.0]
    assert _cards(path, "b")[0] == "1J"
    with pytest.raises(ValueError, match=r"Column 'c' has integer FITS format 'I'"):
        table.insert_column(path, "c", values, format="I", tscal=2.0)
