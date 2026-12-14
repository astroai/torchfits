"""User header cards that would make a written file wrong or non-standard.

Each case used to write a file that fitsverify rejects, or that reads back
different values: an int8 image whose replayed BZERO=0 undid the signed-byte
convention, BLANK on a float image, and NaN / vector cells / TDIM in an ASCII
table.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import torchfits
from torchfits.hdu import HDUList, TensorHDU

INT8 = torch.tensor([[-128, -1, 0, 127]], dtype=torch.int8)


def _writers(path, data, header):
    return {
        "write": lambda: torchfits.write(path, data, header=header, overwrite=True),
        "rice": lambda: torchfits.write(
            path, data, header=header, overwrite=True, compress="RICE_1"
        ),
        "dict": lambda: torchfits.write(
            path, {"data": data, "header": header}, overwrite=True
        ),
        "hdulist": lambda: HDUList([TensorHDU(data=data, header=header)]).write(
            path, overwrite=True
        ),
        "write_tensor": lambda: torchfits.write_tensor(
            path, data, header=header, overwrite=True
        ),
    }


@pytest.mark.parametrize("writer", ["write", "rice", "dict", "hdulist", "write_tensor"])
def test_keyword_prefixes_only_reserve_indexed_names(tmp_path, writer):
    path = str(tmp_path / "metadata.fits")
    data = torch.zeros((4, 4), dtype=torch.int16)
    header = {"NAXISERR": 42, "TFORMAT": "OBS-V2", "ZTILECFG": "survey"}
    _writers(path, data, header)[writer]()
    got = torchfits.read_header(path, hdu=1 if writer == "rice" else 0)
    assert {key: got[key] for key in header} == header


# A header kept over new data (replace_hdu without header=, the CLI's
# transform and cutout) loses its compression cards. Their prefixed ones are
# indexed too, so a keyword that only starts like one stays: ZVALUE, ZNAMES,
# ZTILES and the rest were dropped, and later ZFORMAT and ZCTYPE as well.
LOOKALIKES = {
    "ZVALUE": "a",
    "ZNAMES": "b",
    "ZTILES": "c",
    "ZNAXISER": 1,
    "ZDITHERS": 2,
    "ZFORMAT": "fits",
    "ZCTYPE": "redshift",
    "ZFORM": 3,
}


def test_replace_hdu_keeps_keywords_that_only_start_like_compression_cards(
    tmp_path,
):
    path = str(tmp_path / "kept.fits")
    torchfits.write(path, torch.zeros(2, 2), overwrite=True)
    header = {"EXTNAME": "SCI", **LOOKALIKES}
    torchfits.insert_hdu(path, torch.ones(3, 3), index=1, header=header)
    torchfits.replace_hdu(path, "SCI", torch.full((3, 3), 2.0))
    got = torchfits.read_header(path, "SCI")
    assert {key: got.get(key) for key in LOOKALIKES} == LOOKALIKES


def test_a_kept_header_still_loses_its_indexed_compression_cards():
    from torchfits._io_engine._hdu_rewrite import without_storage_cards
    from torchfits.hdu import Header

    indexed = {
        "ZNAXIS1": 4,
        "ZTILE1": 4,
        "ZNAME1": "BLOCKSIZE",
        "ZVAL1": 32,
        "ZDITHER0": 3,
        "ZFORM2": "1PB",
        "ZCTYP2": "RICE_1",
    }
    kept = without_storage_cards(Header({**LOOKALIKES, **indexed, "BZERO": 0.0}))
    assert dict(kept) == LOOKALIKES


@pytest.mark.parametrize("writer", ["write", "rice", "dict", "hdulist", "write_tensor"])
@pytest.mark.parametrize(
    "header", [{"BZERO": 0}, {"bzero": 0, "BSCALE": 1}, {"BITPIX": 8, "BZERO": 0}]
)
def test_int8_header_bzero_does_not_override_signed_byte_convention(
    tmp_path, writer, header
):
    path = str(tmp_path / "i8.fits")
    _writers(path, INT8, {**header, "OBJECT": "x"})[writer]()
    hdu = 1 if writer == "rice" else 0
    assert torch.equal(torchfits.read(path, hdu=hdu), INT8)
    assert torchfits.read_header(path, hdu=hdu)["OBJECT"] == "x"


def test_int8_header_bzero_insert_and_replace_hdu(tmp_path):
    path = str(tmp_path / "i8.fits")
    torchfits.write(path, torch.zeros(1, 4, dtype=torch.int8), overwrite=True)
    torchfits.insert_hdu(path, INT8, header={"BZERO": 0}, index=1)
    torchfits.replace_hdu(path, 0, INT8, header={"BZERO": 0})
    assert torch.equal(torchfits.read(path, hdu=0), INT8)
    assert torch.equal(torchfits.read(path, hdu=1), INT8)


@pytest.mark.parametrize("writer", ["write", "rice", "dict", "hdulist"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_blank_is_dropped_from_float_images(tmp_path, writer, dtype):
    path = str(tmp_path / "f.fits")
    data = torch.ones(4, 4, dtype=dtype)
    with pytest.warns(UserWarning, match="BLANK"):
        _writers(path, data, {"BLANK": -99, "OBJECT": "x"})[writer]()
    hdu = 1 if writer == "rice" else 0
    header = torchfits.read_header(path, hdu=hdu)
    assert "BLANK" not in header and header["OBJECT"] == "x"
    assert torch.equal(torchfits.read(path, hdu=hdu), data)


def test_blank_from_an_integer_header_is_dropped_silently(tmp_path):
    path = str(tmp_path / "f.fits")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        torchfits.write(
            path, torch.ones(2, 2), header={"BITPIX": 16, "BLANK": -1}, overwrite=True
        )
    assert "BLANK" not in torchfits.read_header(path)


def test_blank_kept_on_integer_images(tmp_path):
    path = str(tmp_path / "i.fits")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        torchfits.write(
            path,
            torch.ones(2, 2, dtype=torch.int16),
            header={"BLANK": -99},
            overwrite=True,
        )
    assert torchfits.read_header(path)["BLANK"] == -99


def _write_ascii(path, data, *, stream, **kw):
    if stream:
        with torchfits.table.writer(
            path, overwrite=True, table_type="ascii", **kw
        ) as w:
            w.write(data)
    else:
        torchfits.table.write(path, data, overwrite=True, table_type="ascii", **kw)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "column, match",
    [
        # A NaN is a null, the column's TNULLn text: refused without one.
        (np.array([1.0, np.nan]), "no TNULLn"),
        (np.array([1.0, np.inf], dtype=np.float32), "infinite"),
        (torch.tensor([1.0, float("nan")]), "no TNULLn"),
        ([1.0, float("-inf")], "infinite"),
    ],
    ids=["nan64", "inf32", "tensor", "list"],
)
def test_ascii_table_refuses_non_finite(tmp_path, stream, column, match):
    path = tmp_path / "t.fits"
    with pytest.raises(ValueError, match=match):
        _write_ascii(str(path), {"a": column}, stream=stream)
    assert not path.exists()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "data, schema",
    [
        ({"a": np.arange(6.0).reshape(2, 3)}, None),
        ({"a": np.arange(8.0).reshape(2, 2, 2)}, None),
        ({"a": np.arange(4.0).reshape(2, 2)}, {"a": {"tdim": "(2)"}}),
    ],
    ids=["vector", "cell", "schema-tdim"],
)
def test_ascii_table_refuses_vector_cells_and_tdim(tmp_path, stream, data, schema):
    path = tmp_path / "t.fits"
    with pytest.raises(ValueError, match="ASCII tables"):
        _write_ascii(str(path), data, stream=stream, schema=schema)
    assert not path.exists()


def _cells_object_array():
    out = np.empty(2, dtype=object)
    out[0], out[1] = np.array([1, 2], np.int16), np.array([3], np.int16)
    return out


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "data, schema",
    [
        ({"k": np.arange(2), "v": [np.array([1, 2]), np.array([3])]}, None),
        ({"v": _cells_object_array()}, None),
        ({"v": [[1.5, 2.0], [3.0]]}, None),
        ({"v": np.arange(2, dtype=np.int32)}, {"v": {"format": "PJ"}}),
    ],
    ids=["arrays", "object-array", "lists", "schema-format"],
)
def test_ascii_table_refuses_variable_length_cells(tmp_path, stream, data, schema):
    # CFITSIO refused them with "Failed to create table" (or std::bad_cast).
    path = tmp_path / "t.fits"
    with pytest.raises(ValueError, match="'v': ASCII tables have no variable-length"):
        _write_ascii(str(path), data, stream=stream, schema=schema)
    assert not path.exists()


def test_ascii_insert_column_refuses_a_variable_length_format(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"k": np.arange(2, dtype=np.int16)}, table_type="ascii")
    before = open(path, "rb").read()
    cells = [np.array([1, 2], np.int16), np.array([3], np.int16)]
    with pytest.raises(ValueError, match="'v': ASCII tables have no variable-length"):
        torchfits.table.insert_column(path, "v", cells, format="1PI")
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("stream", [False, True])
def test_ascii_table_drops_header_tdim(tmp_path, stream):
    path = str(tmp_path / "t.fits")
    with pytest.warns(UserWarning, match="TDIM1"):
        _write_ascii(
            path,
            {"a": np.array([1.0, 2.0])},
            stream=stream,
            header={"TDIM1": "(1)", "OBJECT": "x"},
        )
    header = torchfits.read_header(path, hdu=1)
    assert "TDIM1" not in header and header["OBJECT"] == "x"
    assert torchfits.table.read(path).column("a").to_pylist() == [1.0, 2.0]


def test_ascii_table_of_finite_scalars_still_writes(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(
        path,
        {"a": np.array([1.5, -2.0]), "n": np.array([1, 2]), "s": ["x", "yy"]},
        overwrite=True,
        table_type="ascii",
    )
    got = torchfits.table.read(path).to_pydict()
    assert got == {"a": [1.5, -2.0], "n": [1, 2], "s": ["x", "yy"]}
