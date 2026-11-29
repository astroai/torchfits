"""Astronomy-aware augmentation (plan ML-6): flips/turns, crops, cutouts,
flux-conserving rebinning and ivar noise.

Checked against numpy references, for flux and variance conservation, for
companions moving with the flux, for seeded determinism, for batched ==
per-sample, and for no host synchronisation (``host_sync_guard``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from host_sync_guard import no_host_sync

from torchfits.transforms import (
    Compose,
    IvarNoise,
    Payload,
    RandomCrop,
    RandomCutout,
    RandomDihedral,
    RandomFlip,
    RandomRot90,
    Rebin,
)


def _payload(b: int = 3, c: int = 2, h: int = 6, w: int = 6) -> dict[str, Any]:
    """Companions are functions of the flux, so a consistent move is checkable."""
    flux = torch.arange(b * c * h * w, dtype=torch.float32).view(b, c, h, w)
    return {
        "flux": flux,
        "ivar": flux * 2 + 1,
        "mask": flux.long() % 3 != 0,
        "dq": flux.to(torch.int32),
        "target": flux + 0.5,
        "wavelength": torch.arange(4.0),
    }


def _consistent(out: dict[str, Any]) -> None:
    flux = out["flux"]
    assert torch.equal(out["ivar"], flux * 2 + 1)
    assert torch.equal(out["mask"], flux.long() % 3 != 0)
    assert torch.equal(out["dq"], flux.to(torch.int32))
    assert torch.equal(out["target"], flux + 0.5)
    # Not a per-pixel companion: carried through untouched.
    assert torch.equal(out["wavelength"], torch.arange(4.0))


def _np_dihedral(a: np.ndarray, code: int) -> np.ndarray:
    k, f = code % 4, code // 4
    return np.rot90(np.flip(a, -1) if f else a, k, axes=(-2, -1))


def _inverse_codes(codes: torch.Tensor) -> torch.Tensor:
    return torch.where(codes < 4, (4 - codes) % 4, codes)


# -- dihedral group ---------------------------------------------------------


@pytest.mark.parametrize("code", range(8))
def test_dihedral_matches_numpy(code: int) -> None:
    x = torch.randn(2, 3, 5, 5, dtype=torch.float64)
    codes = torch.full((2,), code)
    out = RandomDihedral()._apply(x, codes)
    np.testing.assert_array_equal(out.numpy(), _np_dihedral(x.numpy(), code))
    assert torch.equal(RandomDihedral()._apply(out, _inverse_codes(codes)), x)


@pytest.mark.parametrize("code", [0, 2, 4, 6])
def test_flips_of_rectangular_images_match_numpy(code: int) -> None:
    x = torch.randn(2, 3, 4, 7)
    out = RandomFlip()._apply(x, torch.full((2,), code))
    np.testing.assert_array_equal(out.numpy(), _np_dihedral(x.numpy(), code))


def test_flip_axes_and_probability() -> None:
    x = torch.randn(64, 1, 3, 5)
    flipped = RandomFlip(p=1.0, axes="x")(x)
    np.testing.assert_array_equal(flipped.numpy(), np.flip(x.numpy(), -1))
    flipped = RandomFlip(p=1.0, axes=("y",))(x)
    np.testing.assert_array_equal(flipped.numpy(), np.flip(x.numpy(), -2))
    assert torch.equal(RandomFlip(p=0.0)(x), x)


@pytest.mark.parametrize("cls", [RandomFlip, RandomRot90, RandomDihedral])
def test_dihedral_batched_equals_per_sample(cls: Any) -> None:
    x = torch.randn(5, 3, 6, 6)
    t = cls(generator=0)
    batched = t(x)
    codes = t._last_codes
    assert codes.shape == (5,)
    for i in range(5):
        assert torch.equal(batched[i], t._apply(x[i], codes[i : i + 1]))


@pytest.mark.parametrize("cls", [RandomFlip, RandomRot90, RandomDihedral])
def test_dihedral_moves_every_companion(cls: Any) -> None:
    out = cls(generator=3, extra_keys=("target",))(_payload())
    _consistent(out)


def test_dihedral_all_codes_are_drawn_and_samples_differ() -> None:
    t = RandomDihedral(generator=0)
    t(torch.zeros(512, 1, 2, 2))
    assert set(t._last_codes.tolist()) == set(range(8))
    t = RandomRot90(generator=0)
    t(torch.zeros(256, 1, 2, 2))
    assert set(t._last_codes.tolist()) == {0, 1, 2, 3}


def test_dihedral_inverse_round_trips_tensors_and_payloads() -> None:
    x = torch.randn(4, 2, 8, 8)
    t = RandomDihedral(generator=1)
    assert torch.equal(t.inverse(t(x)), x)
    # A Payload carries its own draw, so several can be in flight.
    a, b = Payload(flux=x, ivar=x.abs()), Payload(flux=x + 1, ivar=x.abs())
    ta, tb = t(a), t(b)
    ra, rb = t.inverse(ta), t.inverse(tb)
    assert torch.equal(ra.flux, x) and torch.equal(ra.ivar, x.abs())
    assert torch.equal(rb.flux, x + 1)


def test_dihedral_refuses_non_square_turns_and_mask_argument() -> None:
    with pytest.raises(ValueError, match="square"):
        RandomRot90()(torch.zeros(2, 1, 4, 5))
    with pytest.raises(ValueError, match="square"):
        RandomDihedral()(torch.zeros(4, 5))
    with pytest.raises(ValueError, match="Carry the mask in the payload"):
        RandomFlip()(torch.zeros(4, 4), mask=torch.ones(4, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="Carry the mask in the payload"):
        Compose([RandomFlip()])(
            torch.zeros(4, 4), mask=torch.ones(4, 4, dtype=torch.bool)
        )
    with pytest.raises(RuntimeError, match="prior forward"):
        RandomFlip().inverse(torch.zeros(4, 4))


def test_misaligned_companion_names_the_key() -> None:
    bad = {"flux": torch.zeros(2, 1, 4, 4), "ivar": torch.zeros(2, 1, 4, 3)}
    with pytest.raises(ValueError, match="'ivar'"):
        RandomFlip()(bad)


# -- seeding -----------------------------------------------------------------


@pytest.mark.parametrize(
    "factory",
    [
        lambda g: RandomFlip(generator=g),
        lambda g: RandomRot90(generator=g),
        lambda g: RandomDihedral(generator=g),
        lambda g: RandomCrop(4, generator=g),
        lambda g: RandomCutout(3, count=2, generator=g),
        lambda g: IvarNoise(0.5, generator=g),
    ],
    ids=["flip", "rot90", "dihedral", "crop", "cutout", "noise"],
)
def test_seeded_streams_are_reproducible(factory: Any) -> None:
    x = {"flux": torch.randn(16, 2, 8, 8), "ivar": torch.rand(16, 2, 8, 8) + 0.5}

    def run(seed: Any) -> list[torch.Tensor]:
        t = factory(seed)
        return [t(x)["flux"] for _ in range(3)]

    first, again = run(7), run(torch.Generator().manual_seed(7))
    for a, b in zip(first, again):
        torch.testing.assert_close(a, b, equal_nan=True, rtol=0, atol=0)
    # The stream advances between calls, and another seed differs.
    assert not torch.equal(torch.nan_to_num(first[0]), torch.nan_to_num(first[1]))
    other = run(8)
    assert not torch.equal(torch.nan_to_num(first[0]), torch.nan_to_num(other[0]))
    # Without a generator, torch's global RNG drives the draws.
    torch.manual_seed(3)
    g1 = factory(None)(x)["flux"]
    torch.manual_seed(3)
    g2 = factory(None)(x)["flux"]
    torch.testing.assert_close(g1, g2, equal_nan=True, rtol=0, atol=0)


def test_generator_argument_is_validated() -> None:
    with pytest.raises(TypeError, match="generator"):
        RandomFlip(generator="seed")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="generator"):
        RandomFlip(generator=True)  # type: ignore[arg-type]


# -- crops -------------------------------------------------------------------


def test_random_crop_matches_slicing_and_is_per_sample() -> None:
    p = _payload(b=4, c=2, h=9, w=7)
    t = RandomCrop((4, 3), extra_keys=("target",))
    offsets = t._offsets((4,), (9, 7), torch.device("cpu"))
    out = t._apply(p, offsets)
    _consistent(out)
    for i, (r, c) in enumerate(offsets.tolist()):
        ref = p["flux"][i, :, r : r + 4, c : c + 3]
        assert torch.equal(out["flux"][i], ref)
        assert torch.equal(t._apply(p["flux"][i], offsets[i : i + 1]), ref)
    assert out["flux"].shape == (4, 2, 4, 3)


def test_random_crop_covers_all_offsets_and_rejects_oversize() -> None:
    t = RandomCrop(2, generator=0)
    offsets = t._offsets((400,), (4, 5), torch.device("cpu"))
    assert set(map(tuple, offsets.tolist())) == {
        (r, c) for r in range(3) for c in range(4)
    }
    with pytest.raises(ValueError, match="larger than the image"):
        RandomCrop(5)(torch.zeros(4, 4))
    with pytest.raises(RuntimeError, match="not available"):
        RandomCrop(2).inverse(torch.zeros(4, 4))


# -- cutouts -----------------------------------------------------------------


def test_random_cutout_blanks_flux_ivar_and_mask_together() -> None:
    p = _payload(b=8, c=3, h=10, w=10)
    t = RandomCutout((3, 4), count=2, fill=0.0, generator=0)
    regions = t._regions((8,), (10, 10), torch.device("cpu"))
    out = t._apply(p, regions)
    cut = regions[:, None].expand(8, 3, 10, 10)
    assert torch.equal(out["flux"], torch.where(cut, 0.0, p["flux"]))
    assert torch.equal(out["ivar"], torch.where(cut, 0.0, p["ivar"]))
    assert torch.equal(out["mask"], p["mask"] & ~cut)
    assert torch.equal(out["dq"], p["dq"])  # flags untouched
    # Each region holds at most count rectangles of the requested size.
    assert ((regions.sum(dim=(-2, -1)) > 0) & (regions.sum(dim=(-2, -1)) <= 24)).all()
    for i in range(8):
        alone = t._apply(
            {k: v[i] for k, v in p.items() if k != "wavelength"}, regions[i : i + 1]
        )
        assert torch.equal(alone["flux"], out["flux"][i])


def test_random_cutout_adds_a_mask_and_promotes_integers() -> None:
    x = torch.ones(2, 1, 6, 6, dtype=torch.int16)
    out = RandomCutout(2, generator=0)({"flux": x})
    assert out["flux"].dtype == torch.float32
    assert torch.equal(out["mask"], torch.isfinite(out["flux"]))
    assert int((~out["mask"]).sum()) == 2 * 4
    kept = RandomCutout(2, fill=0, generator=0)(x)
    assert kept.dtype == torch.int16
    assert torch.equal(RandomCutout(2, p=0.0)(x), x)


# -- rebinning ---------------------------------------------------------------


def _np_rebin(a: np.ndarray, fy: int, fx: int) -> np.ndarray:
    *lead, h, w = a.shape
    return a.reshape(*lead, h // fy, fy, w // fx, fx).sum(axis=(-3, -1))


@pytest.mark.parametrize("factor", [2, (3, 2), (1, 4)])
def test_rebin_matches_numpy_and_conserves_flux(factor: Any) -> None:
    fy, fx = (factor, factor) if isinstance(factor, int) else factor
    rng = np.random.default_rng(0)
    flux = rng.normal(100, 10, (2, 3, 12, 8))
    ivar = rng.uniform(0.5, 2.0, flux.shape)
    out = Rebin(factor)(
        {"flux": torch.from_numpy(flux), "ivar": torch.from_numpy(ivar)}
    )
    np.testing.assert_allclose(out["flux"].numpy(), _np_rebin(flux, fy, fx), rtol=1e-12)
    np.testing.assert_allclose(
        out["ivar"].numpy(), 1.0 / _np_rebin(1.0 / ivar, fy, fx), rtol=1e-12
    )
    np.testing.assert_allclose(
        out["flux"].sum(dim=(-2, -1)).numpy(), flux.sum(axis=(-2, -1)), rtol=1e-12
    )
    mean = Rebin(factor, reduce="mean")(
        {"flux": torch.from_numpy(flux), "ivar": torch.from_numpy(ivar)}
    )
    n = fy * fx
    np.testing.assert_allclose(
        mean["flux"].numpy(), _np_rebin(flux, fy, fx) / n, rtol=1e-12
    )
    np.testing.assert_allclose(
        mean["ivar"].numpy(), n * n / _np_rebin(1.0 / ivar, fy, fx), rtol=1e-12
    )


def test_rebin_masks_ivar_zero_and_dq() -> None:
    flux = torch.ones(1, 1, 4, 4)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    mask[0, 0, 0, 0] = False
    ivar = torch.full((1, 1, 4, 4), 4.0)
    ivar[0, 0, 3, 3] = 0.0
    dq = torch.zeros(1, 1, 4, 4, dtype=torch.int32)
    dq[0, 0, 0, 1], dq[0, 0, 1, 0], dq[0, 0, 2, 2] = 1, 4, 8
    payload = {"flux": flux, "ivar": ivar, "mask": mask, "dq": dq}
    out = Rebin(2)(payload)
    assert torch.isnan(out["flux"][0, 0, 0, 0])
    assert out["flux"][0, 0, 0, 1] == 4 and out["flux"][0, 0, 1, 1] == 4
    assert torch.equal(out["mask"][0, 0], torch.tensor([[False, True], [True, True]]))
    assert out["ivar"][0, 0, 0, 0] == 0  # invalid block
    assert out["ivar"][0, 0, 1, 1] == 0  # one pixel without information
    assert out["ivar"][0, 0, 0, 1] == pytest.approx(1.0)  # 1 / (4 * 1/4)
    assert torch.equal(
        out["dq"][0, 0], torch.tensor([[5, 0], [0, 8]], dtype=torch.int32)
    )

    rescaled = Rebin(2, partial="rescale")(payload)
    assert rescaled["flux"][0, 0, 0, 0] == pytest.approx(4.0)  # 3 valid * 4/3
    assert rescaled["mask"].all()
    # var = (4/3)^2 * 3 * (1/4) -> ivar = 3 / 4
    assert rescaled["ivar"][0, 0, 0, 0] == pytest.approx(0.75)
    # A non-finite flux pixel counts as invalid even without a mask.
    nan_flux = flux.clone()
    nan_flux[0, 0, 2, 3] = float("nan")
    plain = Rebin(2)(nan_flux)
    assert torch.isnan(plain[0, 0, 1, 1]) and plain[0, 0, 0, 0] == 4


def test_rebin_inverse_is_a_flux_conserving_right_inverse() -> None:
    y = {
        "flux": torch.randn(2, 3, 4, 5, dtype=torch.float64),
        "ivar": torch.rand(2, 3, 4, 5, dtype=torch.float64) + 1,
    }
    for reduce in ("sum", "mean"):
        t = Rebin((2, 3), reduce=reduce)
        up = t.inverse(y)
        assert up["flux"].shape == (2, 3, 8, 15)
        back = t(up)
        torch.testing.assert_close(back["flux"], y["flux"])
        torch.testing.assert_close(back["ivar"], y["ivar"])
    up = Rebin((2, 3)).inverse(y)
    torch.testing.assert_close(
        up["flux"].sum(dim=(-2, -1)), y["flux"].sum(dim=(-2, -1))
    )


def test_rebin_dtypes_and_errors() -> None:
    counts = torch.full((1, 4, 4), 30000, dtype=torch.int16)
    out = Rebin(2)(counts)
    assert out.dtype == torch.float32 and out[0, 0, 0] == 120000
    half = Rebin(2)(torch.ones(4, 4, dtype=torch.float16))
    assert half.dtype == torch.float16 and half[0, 0] == 4
    with pytest.raises(ValueError, match="multiple of the factor"):
        Rebin(3)(torch.zeros(4, 6))
    with pytest.raises(ValueError, match="Carry the mask"):
        Rebin(2)(torch.zeros(4, 4), mask=torch.ones(4, 4, dtype=torch.bool))
    with pytest.raises(TypeError, match="integer"):
        Rebin(2)({"flux": torch.zeros(4, 4), "dq": torch.zeros(4, 4)})


def test_rebin_batched_equals_per_sample() -> None:
    p = _payload(b=3, c=2, h=6, w=6)
    t = Rebin(3, extra_keys=("target",))
    out = t(p)
    for i in range(3):
        alone = t({k: v[i] for k, v in p.items() if k != "wavelength"})
        for key in ("flux", "ivar", "mask", "dq", "target"):
            torch.testing.assert_close(alone[key], out[key][i], equal_nan=True)


# -- noise -------------------------------------------------------------------


def test_ivar_noise_has_the_ivar_variance_and_propagates() -> None:
    n = 200_000
    ivar = torch.cat([torch.full((n,), 4.0), torch.full((n,), 0.25)]).view(
        2, 1, 400, 500
    )
    ivar[0, 0, 0, :10] = 0.0
    mask = torch.ones_like(ivar, dtype=torch.bool)
    mask[1, 0, 0, :10] = False
    flux = torch.full_like(ivar, 10.0, dtype=torch.float64)
    out = IvarNoise(scale=1.0, generator=0)({"flux": flux, "ivar": ivar, "mask": mask})
    delta = out["flux"] - flux
    assert delta[0].std().item() == pytest.approx(0.5, rel=0.01)
    assert delta[1].std().item() == pytest.approx(2.0, rel=0.01)
    assert abs(delta[0].mean().item()) < 0.01
    assert (delta[0, 0, 0, :10] == 0).all()  # no information: no noise
    assert (delta[1, 0, 0, :10] == 0).all()  # masked: no noise
    torch.testing.assert_close(out["ivar"], ivar / 2)
    assert torch.equal(out["mask"], mask)
    kept = IvarNoise(0.1, propagate_ivar=False, generator=0)(
        {"flux": flux, "ivar": ivar}
    )
    assert kept["ivar"] is ivar
    explicit = IvarNoise(generator=0)({"flux": flux, "ivar": ivar}, mask=mask)
    assert (explicit["flux"] - flux)[1, 0, 0, :10].eq(0).all()


def test_ivar_noise_batched_equals_per_sample_and_needs_ivar() -> None:
    flux = torch.randn(3, 2, 5, 5)
    ivar = torch.rand(3, 2, 5, 5) + 0.1
    noise = torch.randn(3, 2, 5, 5)
    t = IvarNoise(0.7)
    out = t._apply({"flux": flux, "ivar": ivar}, noise)
    for i in range(3):
        alone = t._apply({"flux": flux[i], "ivar": ivar[i]}, noise[i])
        torch.testing.assert_close(alone["flux"], out["flux"][i])
        torch.testing.assert_close(
            out["flux"][i], flux[i] + 0.7 * noise[i] / ivar[i].sqrt()
        )
    with pytest.raises(ValueError, match="'ivar' companion"):
        t(flux)
    p = t(Payload(flux=flux, ivar=ivar))
    assert isinstance(p, Payload)


# -- device-resident contract ------------------------------------------------


@pytest.mark.parametrize(
    "factory",
    [
        lambda g: RandomFlip(generator=g, extra_keys=("target",)),
        lambda g: RandomRot90(generator=g),
        lambda g: RandomDihedral(generator=g),
        lambda g: RandomCrop(4, generator=g),
        lambda g: RandomCutout(3, count=2, p=0.5, generator=g),
        lambda g: Rebin(2, partial="rescale"),
        lambda g: IvarNoise(0.5, generator=g),
    ],
    ids=["flip", "rot90", "dihedral", "crop", "cutout", "rebin", "noise"],
)
@pytest.mark.parametrize("seeded", [False, True])
def test_augmentations_never_sync_with_the_host(factory: Any, seeded: bool) -> None:
    p = {k: v for k, v in _payload(b=4, c=2, h=8, w=8).items() if k != "wavelength"}
    p["ivar"] = p["ivar"].float()
    t = factory(torch.Generator().manual_seed(0) if seeded else None)
    with no_host_sync():
        out = t(p)
        pipeline = Compose([RandomDihedral(), RandomCrop(6), RandomCutout(2)])
        pipeline(Payload(flux=p["flux"], ivar=p["ivar"], mask=p["mask"]))
    assert out["flux"].shape[0] == 4


def test_meta_device_and_empty_batches() -> None:
    meta = {
        "flux": torch.zeros(2, 1, 4, 4, device="meta"),
        "ivar": torch.ones(2, 1, 4, 4, device="meta"),
    }
    for t in (RandomDihedral(), RandomCrop(2), RandomCutout(2), Rebin(2), IvarNoise()):
        out = t(meta)
        assert out["flux"].device.type == "meta"
    empty = torch.zeros(0, 3, 4, 4)
    for t in (RandomDihedral(), RandomCrop(2), RandomCutout(2), Rebin(2)):
        assert t(empty).shape[0] == 0
