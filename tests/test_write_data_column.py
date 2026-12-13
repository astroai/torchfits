"""A table column named ``data`` is a column on every write path.

``write()`` reads a plain dict with a ``data`` key as the image form
``{"data": ..., "header": ...}``. ``table.write`` handed its column dict to
``write()``, so ``{"data": x}`` came out as an IMAGE and ``{"data": x,
"flux": y}`` raised; an Arrow / pandas table with a ``data`` column was
read the same way by ``write()`` (an image, or ``std::bad_cast``), and
``insert_hdu`` refused such a dict outright.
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


def test_insert_hdu_takes_a_column_named_data(tmp_path):
    path = str(tmp_path / "m.fits")
    torchfits.write(path, torch.zeros(2, 2))
    torchfits.insert_hdu(path, {"data": np.arange(3.0)}, index=1)
    assert _columns(path) == {"data": [0.0, 1.0, 2.0]}
