"""An offset convention needs TSCAL exactly 1, on every reader.

The native reader (as CFITSIO) takes ``TZERO = 32768`` on an ``I`` column as
uint16 only under ``TSCAL = 1``; the Arrow schema took any TSCAL within 1e-5
of 1, so ``table.read`` typed a column under ``TSCAL = 1.000001`` uint16 and
cast its scaled float64 values into it (-0.0328 read as 0).
"""

import numpy as np
import pytest

from torchfits import table

fits = pytest.importorskip("astropy.io.fits")


def _column(tmp_path, tscal, tzero=32768):
    path = tmp_path / "t.fits"
    hdu = fits.BinTableHDU.from_columns(
        [fits.Column("A", "I", array=np.int16([-32768, 0, 100]))]
    )
    hdu.writeto(str(path))
    with fits.open(str(path), mode="update") as hdul:
        hdul[1].header["TZERO1"] = tzero
        hdul[1].header["TSCAL1"] = tscal
    return path


def test_a_tscal_near_one_scales_the_column(tmp_path):
    path = _column(tmp_path, 1.000001)
    column = table.read(str(path)).column("A")
    expected = [-32768 * 1.000001 + 32768, 32768.0, 100 * 1.000001 + 32768]
    assert str(column.type) == "double"
    assert column.to_pylist() == pytest.approx(expected, rel=1e-12)
    torch_values = table.read_torch(str(path))["A"].tolist()
    assert torch_values == pytest.approx(expected, rel=1e-12)


def test_a_tscal_of_one_is_the_offset_convention(tmp_path):
    path = _column(tmp_path, 1.0)
    column = table.read(str(path)).column("A")
    assert str(column.type) == "uint16"
    assert column.to_pylist() == [0, 32768, 32868]
