"""``FitsSpectrumDataset(row=...)`` with one wavelength grid for every row.

DESI coadds store ``B_FLUX`` as ``(n_target, n_wave)`` rows but
``B_WAVELENGTH`` as one 1-D grid. ``row=`` used to reject the 1-D wavelength
HDU ("needs a multi-row HDU"), so the DESI layout could not be read with its
wavelengths (plan ML-8 recipes).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchfits.data import FitsSpectrumDataset
from torchfits.hdu import HDUList, TensorHDU


def _desi(path: Path) -> str:
    hdus = [TensorHDU(torch.empty(0))]
    for arm, n in (("B", 5), ("R", 4)):
        hdus += [
            TensorHDU(
                torch.arange(float(n)) + 100 * len(arm),
                {"EXTNAME": f"{arm}_WAVELENGTH"},
            ),
            TensorHDU(torch.arange(3.0 * n).view(3, n), {"EXTNAME": f"{arm}_FLUX"}),
        ]
    HDUList(hdus).write(str(path), overwrite=True)
    return str(path)


def test_rows_share_a_one_dimensional_wavelength_grid(tmp_path: Path) -> None:
    path = _desi(tmp_path / "coadd.fits")
    ds = FitsSpectrumDataset(
        [path],
        hdu=["B_FLUX", "R_FLUX"],
        wavelength_hdu=["B_WAVELENGTH", "R_WAVELENGTH"],
        row=2,
        layout="concat",
    )
    item = ds[0]
    assert item["flux"].tolist() == [10, 11, 12, 13, 14, 8, 9, 10, 11]
    assert item["wavelength"].shape == item["flux"].shape


def test_a_one_dimensional_flux_with_row_still_raises(tmp_path: Path) -> None:
    path = _desi(tmp_path / "coadd.fits")
    ds = FitsSpectrumDataset([path], hdu="B_WAVELENGTH", row=0)
    with pytest.raises(ValueError, match="multi-row"):
        ds[0]
