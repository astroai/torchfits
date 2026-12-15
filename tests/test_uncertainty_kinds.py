"""``transforms.ivar_from`` / ``sigma_from``: one rule for uncertainty planes.

FITS uncertainty planes come as inverse variance, variance or sigma. The
conversion lived only inside ``FitsMultiBandDataset``, so every pipeline that
read planes itself (a staged loader, a cutout service) wrote its own copy.
"""

from __future__ import annotations

import math

import pytest
import torch

from torchfits.transforms import ivar_from, mask_from_ivar, sigma_from

INF, NAN = math.inf, math.nan


def test_ivar_from_each_kind():
    var = torch.tensor([4.0, 0.25, 0.0, -1.0, INF, NAN], dtype=torch.float64)
    expected = torch.tensor([0.25, 4.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    assert torch.equal(ivar_from(var, "variance"), expected)
    sig = torch.tensor([2.0, 0.5, 0.0, 1e300, INF, NAN], dtype=torch.float64)
    assert torch.equal(
        ivar_from(sig, "sigma"),
        torch.tensor([0.25, 4.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64),
    )
    ivar = torch.tensor([1.0, NAN, -2.0])
    assert ivar_from(ivar, "ivar") is ivar


def test_sigma_from_each_kind():
    var = torch.tensor([4.0, 0.25, 0.0, -1.0, INF, NAN], dtype=torch.float64)
    assert torch.equal(
        sigma_from(var, "variance"),
        torch.tensor([2.0, 0.5, INF, INF, INF, INF], dtype=torch.float64),
    )
    ivar = torch.tensor([4.0, 0.25, 0.0, -3.0, NAN], dtype=torch.float64)
    assert torch.equal(
        sigma_from(ivar, "ivar"),
        torch.tensor([0.5, 2.0, INF, INF, INF], dtype=torch.float64),
    )
    sig = torch.tensor([1.0, NAN])
    assert sigma_from(sig, "sigma") is sig


def test_round_trips_and_validity_agree():
    g = torch.Generator().manual_seed(0)
    var = torch.rand(1000, generator=g, dtype=torch.float64) * 10 + 1e-3
    var[::7] = 0.0
    ivar = ivar_from(var, "variance")
    sigma = sigma_from(var, "variance")
    assert torch.equal(mask_from_ivar(ivar), torch.isfinite(sigma))
    ok = torch.isfinite(sigma)
    torch.testing.assert_close(
        ivar_from(sigma, "sigma")[ok], ivar[ok], rtol=1e-15, atol=0
    )
    torch.testing.assert_close(
        sigma_from(ivar, "ivar")[ok], sigma[ok], rtol=1e-15, atol=0
    )


def test_sigma_is_computed_in_the_input_dtype():
    var = torch.tensor([2.0, 3.0, 1e-7, 12345.678], dtype=torch.float64)
    got = sigma_from(var, "variance").to(torch.float32)
    assert torch.equal(got, torch.sqrt(var).to(torch.float32))


def test_invalid_pixels_get_no_gradient():
    var = torch.tensor([4.0, 0.0, -1.0], requires_grad=True)
    (
        ivar_from(var, "variance").sum() + sigma_from(var, "variance")[:1].sum()
    ).backward()
    assert torch.isfinite(var.grad).all()
    assert var.grad[1:].abs().sum() == 0


@pytest.mark.parametrize("fn", [ivar_from, sigma_from])
def test_unknown_kind_is_refused(fn):
    with pytest.raises(ValueError, match="kind must be one of"):
        fn(torch.ones(2), "inverse_variance")


def test_multiband_dataset_uses_the_same_rule(tmp_path):
    import torchfits
    from torchfits.data import Band, Ext, FitsMultiBandDataset

    sci = torch.ones((4, 4), dtype=torch.float32)
    var = torch.tensor([[4.0, 0.0, -1.0, 0.25]] * 4, dtype=torch.float32)
    path = tmp_path / "b.fits"
    torchfits.write(str(path), [sci, var], overwrite=True)
    ds = FitsMultiBandDataset(
        [str(path)],
        bands=[Band("r", sci=Ext(0), variance=Ext(1))],
        return_label=False,
    )
    assert torch.equal(ds[0]["ivar"][0], ivar_from(var, "variance"))
