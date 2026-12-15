"""Variable-length int8 / uint16 / uint32 / uint64 cells use the FITS offset
conventions (TZERO = -128 / 32768 / 2**31 / 2**63), whatever form they come
in and whichever writer stores them.

int8 cells from Arrow, pandas, polars or an object array were written as
plain 1PB with no TZERO, so -1 read back as uint8 255; uint16 / uint32 /
uint64 cells were refused.
"""

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
import torchfits.table as table

from test_table_signed_byte import _raw_cards

CELLS = [[-1, 5], [-128, -1, 0, 127]]


def _objects(cells, dtype=np.int8):
    out = np.empty(len(cells), dtype=object)
    for i, cell in enumerate(cells):
        out[i] = None if cell is None else np.array(cell, dtype=dtype)
    return out


def _cells(path, name="V"):
    return [
        None if c is None else [int(x) for x in c]
        for c in table.read(path, hdu=1)[name].to_pylist()
    ]


def _int8_forms():
    forms = {
        "arrow list": lambda: pa.table({"V": pa.array(CELLS, pa.list_(pa.int8()))}),
        "arrow large_list": lambda: pa.table(
            {"V": pa.array(CELLS, pa.large_list(pa.int8()))}
        ),
        "arrow chunked": lambda: pa.table(
            {"V": pa.chunked_array([pa.array([c], pa.list_(pa.int8())) for c in CELLS])}
        ),
        "arrow sliced": lambda: pa.table(
            {"V": pa.array([[9]] + CELLS, pa.list_(pa.int8())).slice(1)}
        ),
        "object array": lambda: {"V": _objects(CELLS)},
        "tuple of arrays": lambda: {"V": tuple(np.array(c, np.int8) for c in CELLS)},
        "strided views": lambda: {
            "V": np.array(
                [np.array([-1, 9, 5], np.int8)[::2], np.array(CELLS[1], np.int8)],
                dtype=object,
            )
        },
        "pandas": lambda: pytest.importorskip("pandas").DataFrame(
            {"V": [np.array(c, np.int8) for c in CELLS]}
        ),
        "polars": _polars_frame,
    }
    return forms


def _polars_frame():
    pl = pytest.importorskip("polars")
    return pl.DataFrame({"V": CELLS}, schema={"V": pl.List(pl.Int8)})


@pytest.mark.parametrize("form", list(_int8_forms()))
def test_int8_cells_of_every_form_keep_their_sign(tmp_path, form):
    path = str(tmp_path / "v.fits")
    table.write(path, _int8_forms()[form]())
    cards = _raw_cards(path, 1)
    assert cards["TFORM1"].startswith("1PB") and float(cards["TZERO1"]) == -128.0
    assert _cells(path) == CELLS


@pytest.mark.parametrize(
    "make",
    [
        lambda: pa.table({"V": pa.array([[-1, 5], None, [-128]], pa.list_(pa.int8()))}),
        lambda: {"V": _objects([[-1, 5], None, [-128]])},
        lambda: {"V": [np.array([-1, 5], np.int8), None, np.array([-128], np.int8)]},
    ],
    ids=["arrow null", "object None", "list None"],
)
def test_int8_cells_with_null_cells(tmp_path, make):
    path = str(tmp_path / "v.fits")
    table.write(path, make())
    assert float(_raw_cards(path, 1)["TZERO1"]) == -128.0
    assert _cells(path) == [[-1, 5], [], [-128]]


def test_int8_cells_through_torchfits_write_and_compression(tmp_path):
    path = str(tmp_path / "w.fits")
    torchfits.write(path, {"V": _objects(CELLS)})
    assert float(_raw_cards(path, 1)["TZERO1"]) == -128.0
    assert _cells(path) == CELLS

    path = str(tmp_path / "c.fits")
    table.write(path, _int8_forms()["arrow list"](), compress=True)
    assert _cells(path) == CELLS


@pytest.mark.parametrize(
    "kwargs, tform, zero",
    [
        ({"schema": {"V": {"bzero": 0}}}, "1PI", 0.0),
        ({"header": {"TZERO1": 100}}, "1PI", 100.0),
        ({"schema": {"V": {"format": "QB"}}}, "QB", -128.0),
    ],
)
def test_arrow_int8_cells_take_the_caller_layout(tmp_path, kwargs, tform, zero):
    path = str(tmp_path / "v.fits")
    table.write(path, _int8_forms()["arrow list"](), **kwargs)
    cards = _raw_cards(path, 1)
    assert cards["TFORM1"].startswith(tform) and float(cards["TZERO1"]) == zero
    assert _cells(path) == CELLS


def test_stream_batches_of_mixed_int8_forms(tmp_path):
    path = str(tmp_path / "s.fits")
    with table.writer(path) as w:
        w.write(pa.record_batch({"V": pa.array(CELLS[:1], pa.list_(pa.int8()))}))
        w.write({"V": _objects(CELLS[1:])})
        w.write({"V": [torch.tensor([3, -3], dtype=torch.int8)]})
    cards = _raw_cards(path, 1)
    assert cards["TFORM1"].startswith("1PB") and float(cards["TZERO1"]) == -128.0
    assert _cells(path) == CELLS + [[3, -3]]


@pytest.mark.parametrize(
    "dtype, values, zero",
    [
        (np.uint16, [[0, 1, 32768, 65535], [7]], 32768),
        (np.uint32, [[0, 2**31, 2**32 - 1], [7]], 2**31),
        (np.uint64, [[0, 2**63, 2**64 - 1], [7]], 2**63),
    ],
)
@pytest.mark.parametrize("form", ["list", "object array", "arrow"])
def test_unsigned_cells_use_their_offset_convention(
    tmp_path, dtype, values, zero, form
):
    path = str(tmp_path / "u.fits")
    if form == "arrow":
        arrow_type = pa.list_(pa.from_numpy_dtype(np.dtype(dtype)))
        data = pa.table({"V": pa.array(values, arrow_type)})
    elif form == "list":
        data = {"V": [np.array(c, dtype) for c in values]}
    else:
        data = {"V": _objects(values, dtype)}
    table.write(path, data)
    code = {np.uint16: "I", np.uint32: "J", np.uint64: "K"}[dtype]
    cards = _raw_cards(path, 1)
    assert cards["TFORM1"].startswith(f"1P{code}")
    assert int(cards["TZERO1"]) == zero
    assert _cells(path) == values


@pytest.mark.parametrize(
    "first, later",
    [
        (np.array([-1, 5], np.int8), np.array([200], np.uint8)),
        (np.array([200, 5], np.uint8), np.array([-1], np.int8)),
        (np.array([-1, 5], np.int8), np.array([300], np.int16)),
    ],
    ids=["uint8 into int8", "int8 into uint8", "int16 into int8"],
)
def test_stream_refuses_vla_cells_of_another_dtype(tmp_path, first, later):
    # The first batch fixes the column's storage: uint8 200 streamed into an
    # int8 (TZERO = -128) column was stored as its raw byte and read 72.
    path = str(tmp_path / "s.fits")
    with pytest.raises(TypeError, match="'V'"):
        with table.writer(path) as w:
            w.write({"V": [first]})
            w.write({"V": [later]})


def test_stream_casts_vla_cells_the_column_holds(tmp_path):
    # int8 -1 streamed into an int16 column was stored as its signed-byte
    # code and read 127. Boolean cells are no integers (they were stored as
    # 1 and 0): refused, abandoning the stream as any refused batch does.
    path = str(tmp_path / "s.fits")
    with table.writer(path) as w:
        w.write({"V": [np.array([-300, 5], np.int16)]})
        w.write({"V": [np.array([-1], np.int8)]})
    assert _raw_cards(path, 1)["TFORM1"].startswith("1PI")
    assert _cells(path) == [[-300, 5], [-1]]
    bools = str(tmp_path / "b.fits")
    with pytest.raises(TypeError, match="'V' holds booleans"):
        with table.writer(bools) as w:
            w.write({"V": [np.array([-300, 5], np.int16)]})
            w.write({"V": [np.array([True, False])]})
    assert not (tmp_path / "b.fits").exists()


@pytest.mark.parametrize(
    "op",
    ["append_rows", "insert_rows", "update_rows"],
)
@pytest.mark.parametrize("form", ["list", "object array", "tensor", "arrow"])
def test_int8_cells_in_row_mutations(tmp_path, op, form):
    # The writers handed int8 -1 to CFITSIO as the byte 255, which then
    # subtracted TZERO = -128 again: "datatype conversion overflow".
    path = str(tmp_path / "m.fits")
    table.write(path, {"V": [np.array(c, np.int8) for c in CELLS]})
    new = [[-2, 7, -128]]
    if form == "list":
        rows = {"V": [np.array(c, np.int8) for c in new]}
    elif form == "object array":
        rows = {"V": _objects(new)}
    elif form == "tensor":
        rows = {"V": [torch.tensor(c, dtype=torch.int8) for c in new]}
    else:
        rows = {"V": pa.array(new, pa.list_(pa.int8()))}
    if op == "append_rows":
        table.append_rows(path, rows)
        expect = CELLS + new
    elif op == "insert_rows":
        table.insert_rows(path, rows, row=1)
        expect = CELLS[:1] + new + CELLS[1:]
    else:
        table.update_rows(path, rows, slice(1, 2))
        expect = CELLS[:1] + new
    cards = _raw_cards(path, 1)
    assert cards["TFORM1"].startswith("1PB") and float(cards["TZERO1"]) == -128.0
    assert _cells(path) == expect


def test_unsigned_cells_in_row_mutations(tmp_path):
    path = str(tmp_path / "u.fits")
    table.write(path, {"V": [np.array([1, 65535], np.uint16)]})
    table.append_rows(path, {"V": [[0, 32768, 65535]]})
    table.update_rows(path, {"V": [np.array([2, 40000], np.uint16)]}, slice(0, 1))
    assert _cells(path) == [[2, 40000], [0, 32768, 65535]]


@pytest.mark.parametrize(
    "existing, cells",
    [
        ([np.array([1, 200], np.uint8)], [np.array([-1], np.int8)]),
        ([np.array([-1, 5], np.int8)], [np.array([200], np.int16)]),
    ],
    ids=["int8 into uint8 cells", "200 into int8 cells"],
)
def test_row_mutations_refuse_cell_values_the_column_cannot_hold(
    tmp_path, existing, cells
):
    # int8 -1 into a plain 1PB column was stored as 255.
    path = str(tmp_path / "r.fits")
    table.write(path, {"V": existing})
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match="'V'"):
        table.append_rows(path, {"V": cells})
    with pytest.raises(ValueError, match="'V'"):
        table.update_rows(path, {"V": cells}, slice(0, 1))
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("form", ["list", "object array", "tensor", "arrow"])
def test_insert_column_of_int8_cells(tmp_path, form):
    path = str(tmp_path / "i.fits")
    table.write(path, {"K": np.arange(2, dtype=np.int16)})
    if form == "list":
        values = [np.array(c, np.int8) for c in CELLS]
    elif form == "object array":
        values = _objects(CELLS)
    elif form == "tensor":
        values = [torch.tensor(c, dtype=torch.int8) for c in CELLS]
    else:
        values = pa.array(CELLS, pa.list_(pa.int8()))
    table.insert_column(path, "V", values)
    cards = _raw_cards(path, 1)
    assert cards["TFORM2"].startswith("1PB") and float(cards["TZERO2"]) == -128.0
    assert _cells(path) == CELLS


@pytest.mark.parametrize(
    "values",
    [
        [np.array([3, -3], np.int8), np.array([-128], np.int8)],
        [[3, -3], [-128]],
    ],
    ids=["int8 cells", "python ints"],
)
def test_replace_column_of_int8_cells(tmp_path, values):
    # The replacement's int8 bytes were stored under TZERO = -128 as they
    # were: -128 read back as 0.
    path = str(tmp_path / "r.fits")
    table.write(path, {"V": [np.array(c, np.int8) for c in CELLS]})
    table.replace_column(path, "V", values)
    cards = _raw_cards(path, 1)
    assert cards["TFORM1"].startswith("1PB") and float(cards["TZERO1"]) == -128.0
    assert _cells(path) == [[3, -3], [-128]]


CONVENTION_CELLS = [
    (np.int8, [[-1, 5], [-128, 127]]),
    (np.uint16, [[0, 65535], [32768]]),
    (np.uint32, [[0, 2**32 - 1], [2**31]]),
    (np.uint64, [[0, 2**64 - 1], [2**63 + 1]]),
]


@pytest.mark.parametrize("dtype, values", CONVENTION_CELLS)
def test_convention_vla_columns_read_in_their_dtype(tmp_path, dtype, values):
    # 1PB with TZERO = -128 and 1PI / 1PJ with 2**15 / 2**31 read as
    # float64 cells, where their fixed-width forms read as int8 / uint16 /
    # uint32 (and CFITSIO's equivalent type is TSBYTE / TUSHORT / TULONG).
    path = str(tmp_path / "v.fits")
    cells = [np.array(c, dtype) for c in values]
    table.write(path, {"V": cells, "K": np.arange(2, dtype=np.int16)})
    want = pa.from_numpy_dtype(np.dtype(dtype))
    torch_dtype = torch.from_numpy(np.zeros(0, dtype)).dtype
    assert table.schema(path).field("V").type.value_type == want
    for got in (
        table.read(path)["V"],
        table.read(path, where="K > 9")["V"],  # no row
        pa.Table.from_batches(list(table.scan(path, batch_size=1)))["V"],
    ):
        assert got.type.value_type == want
    assert table.read(path)["V"].to_pylist() == values
    for got in (table.read_torch(path)["V"], torchfits.read(path, hdu=1)["V"]):
        assert [c.dtype for c in got] == [torch_dtype] * 2
        assert [c.tolist() for c in got] == values
    with torchfits.open(path) as f:
        assert [c.tolist() for c in f[1]["V"]] == values


@pytest.mark.parametrize("dtype, values", CONVENTION_CELLS)
def test_rewrites_keep_convention_vla_columns(tmp_path, dtype, values):
    # A rewrite read the column back as float64 and stored it as is:
    # "datatype conversion overflow" (uint64: unsupported dtype).
    path = str(tmp_path / "v.fits")
    table.write(path, {"V": [np.array(c, dtype) for c in values]})
    table.insert_column(path, "K", np.arange(2, dtype=np.int16))
    table.replace_column(path, "K", np.arange(2, dtype=np.int16) + 5)
    cards = _raw_cards(path, 1)
    assert (
        int(float(cards["TZERO1"]))
        == {
            np.int8: -128,
            np.uint16: 2**15,
            np.uint32: 2**31,
            np.uint64: 2**63,
        }[dtype]
    )
    assert table.read(path)["V"].to_pylist() == values
