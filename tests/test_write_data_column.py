"""A table column named ``data`` is a column on every write path.

``write()`` reads a plain dict with a ``data`` key as the image form
``{"data": ..., "header": ...}``. ``table.write`` handed its column dict to
``write()``, so ``{"data": x}`` came out as an IMAGE and ``{"data": x,
"flux": y}`` raised; an Arrow / pandas table with a ``data`` column was
read the same way by ``write()`` (an image, or ``std::bad_cast``),
``insert_hdu`` refused such a dict outright, and ``TableHDU.to_fits``
wrote the column as an image (or raised next to other columns).

``insert_hdu`` / ``replace_hdu`` take ``{"data": ..., "flux": ...}`` as a
table. ``{"data": ...}`` alone (or with ``"header"``) is the image form to
``write()``; taken as a table it turned an image extension into a BINTABLE,
so it is refused with a message naming both readings. A dict without a
``data`` key is a table to all of them, ``{"header": column}`` included.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

pa = pytest.importorskip("pyarrow")


def _kinds(path):
    with torchfits.open(path) as hdul:
        return [type(h).__name__ for h in hdul]


def _columns(path):
    return torchfits.table.read(path, hdu=1).to_pydict()


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
@pytest.mark.parametrize(
    "cols",
    [
        {"data": np.arange(3.0)},
        {"data": np.arange(3.0), "flux": np.arange(3.0) * 2},
    ],
    ids=["data", "data+flux"],
)
def test_table_write_keeps_a_column_named_data(tmp_path, cols, compress):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, cols, compress=compress)
    assert _columns(path) == {name: values.tolist() for name, values in cols.items()}


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
def test_write_takes_an_arrow_table_with_a_data_column_as_a_table(tmp_path, compress):
    path = str(tmp_path / "t.fits")
    torchfits.write(path, pa.table({"data": [1.0, 2.0, 3.0]}), compress=compress)
    assert _columns(path) == {"data": [1.0, 2.0, 3.0]}


def test_write_takes_a_dataframe_with_a_data_column_as_a_table(tmp_path):
    pd = pytest.importorskip("pandas")
    path = str(tmp_path / "t.fits")
    frame = pd.DataFrame({"data": [1.0, 2.0], "flux": [3.0, 4.0]})
    torchfits.write(path, frame)
    assert _columns(path) == {"data": [1.0, 2.0], "flux": [3.0, 4.0]}


def test_write_still_reads_a_data_header_dict_as_an_image(tmp_path):
    path = str(tmp_path / "i.fits")
    torchfits.write(path, {"data": torch.ones(2, 3), "header": {"OBJECT": "M31"}})
    assert _kinds(path) == ["TensorHDU"]
    assert torchfits.read_header(path)["OBJECT"] == "M31"


def test_write_names_the_table_writer_for_a_dict_with_more_keys(tmp_path):
    with pytest.raises(ValueError, match=r"torchfits\.table\.write"):
        torchfits.write(
            str(tmp_path / "t.fits"), {"data": np.arange(3.0), "flux": np.arange(3.0)}
        )


@pytest.mark.parametrize(
    "hdu",
    [
        {"data": np.arange(3.0), "flux": np.arange(3.0)},
        torchfits.TableHDU({"data": np.arange(3.0)}),
    ],
    ids=["dict", "TableHDU"],
)
def test_insert_hdu_takes_a_column_named_data(tmp_path, hdu):
    path = str(tmp_path / "m.fits")
    torchfits.write(path, torch.zeros(2, 2))
    torchfits.insert_hdu(path, hdu, index=1)
    assert _columns(path)["data"] == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "hdu",
    [
        {"data": torch.full((4, 5), 7.0)},
        {"data": torch.full((4, 5), 7.0), "header": {"BUNIT": "adu"}},
    ],
    ids=["data", "data+header"],
)
@pytest.mark.parametrize("op", ["insert", "replace"])
def test_hdu_edits_refuse_the_image_form_dict(tmp_path, hdu, op):
    path = str(tmp_path / "m.fits")
    torchfits.write(path, torch.zeros(2, 2))
    torchfits.insert_hdu(path, torch.ones(4, 5), index=1, header={"EXTNAME": "SCI"})
    with open(path, "rb") as f:
        before = f.read()
    with pytest.raises(ValueError, match="ambiguous"):
        if op == "insert":
            torchfits.insert_hdu(path, hdu, index=2)
        else:
            torchfits.replace_hdu(path, "SCI", hdu)
    with open(path, "rb") as f:
        assert f.read() == before


@pytest.mark.parametrize("op", ["insert", "replace"])
def test_hdu_edits_take_a_lone_column_named_header(tmp_path, op):
    path = str(tmp_path / "m.fits")
    torchfits.write(path, torch.zeros(2, 2))
    column = {"header": np.arange(3.0)}
    if op == "insert":
        torchfits.insert_hdu(path, column, index=1)
    else:
        torchfits.insert_hdu(path, {"x": np.arange(2.0)}, index=1)
        torchfits.replace_hdu(path, 1, column)
    assert torchfits.read_header(path, 1)["XTENSION"] == "BINTABLE"
    assert _columns(path) == {"header": [0.0, 1.0, 2.0]}


@pytest.mark.parametrize(
    "cols",
    [
        {"data": np.arange(3.0)},
        {"data": np.arange(3.0), "flux": np.arange(3.0) * 2},
    ],
    ids=["data", "data+flux"],
)
def test_table_hdu_to_fits_keeps_a_column_named_data(tmp_path, cols):
    path = str(tmp_path / "t.fits")
    torchfits.TableHDU(cols).to_fits(path)
    assert torchfits.read_header(path, hdu=1)["XTENSION"] == "BINTABLE"
    assert _columns(path) == {k: v.tolist() for k, v in cols.items()}


def test_table_hdu_from_fits_round_trips_a_data_column(tmp_path):
    src, copy = str(tmp_path / "src.fits"), str(tmp_path / "copy.fits")
    torchfits.table.write(src, {"data": np.arange(3.0), "flux": np.arange(3.0)})
    torchfits.TableHDU.from_fits(src, 1).to_fits(copy)
    assert _columns(copy) == {"data": [0.0, 1.0, 2.0], "flux": [0.0, 1.0, 2.0]}
