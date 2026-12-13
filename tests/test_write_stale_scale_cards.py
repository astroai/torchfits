"""BSCALE/BZERO copied from a header whose storage the tensor left are dropped.

A uint16 source header (BITPIX=16, BZERO=32768) written with an int32 tensor
(user arithmetic promoted the dtype) kept BZERO, so every value read back
shifted by 32768. Only floats were protected.
"""

import pytest
import torch

import torchfits


def _source_header(tmp_path):
    src = str(tmp_path / "src.fits")
    torchfits.write(src, torch.tensor([[0, 1000, 65535]], dtype=torch.uint16))
    return torchfits.read(src), torchfits.read_header(src)


@pytest.mark.parametrize(
    "wrap, kwargs",
    [
        (lambda y, h: (y, {"header": h}), {}),
        (lambda y, h: (y, {"header": h}), {"compress": True}),
        (lambda y, h: ({"data": y, "header": h}, {}), {"compress": True}),
        (lambda y, h: ([{"data": y, "header": h}], {}), {}),
    ],
)
def test_promoted_int_drops_stale_bzero(tmp_path, wrap, kwargs):
    x, h = _source_header(tmp_path)
    y = x.to(torch.int32) * 2
    data, extra = wrap(y, h)
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, **extra, **kwargs)
    hdu = 1 if kwargs.get("compress") else 0
    assert torchfits.read(out, hdu=hdu).tolist() == y.tolist()


def test_matching_storage_keeps_and_conventions_survive(tmp_path):
    x, h = _source_header(tmp_path)
    out = str(tmp_path / "same.fits")
    torchfits.write(out, x, header=h)  # uint16 again: convention kept
    got = torchfits.read(out)
    assert got.dtype == torch.uint16 and got.tolist() == x.tolist()
    # Stale BITPIX=32 header on a uint16 tensor: the convention cards win.
    torchfits.write(out, x, header={"BITPIX": 32, "BZERO": 7.0}, overwrite=True)
    for compress in (False, True):
        torchfits.write(
            out,
            x,
            header={"BITPIX": 32, "BZERO": 7.0},
            compress=compress,
            overwrite=True,
        )
        got = torchfits.read(out, hdu=1 if compress else 0)
        assert got.dtype == torch.uint16 and got.tolist() == x.tolist()


def test_quantize_keeps_its_scale_over_float_header(tmp_path):
    src = str(tmp_path / "f.fits")
    img = torch.linspace(0, 1, 64).reshape(8, 8)
    torchfits.write(src, img)
    h = torchfits.read_header(src)
    for compress in (False, True):
        out = str(tmp_path / f"q{compress}.fits")
        torchfits.write(out, img, header=h, quantize="robust", compress=compress)
        got = torchfits.read(out, hdu=1 if compress else 0)
        assert torch.allclose(got.float(), img, atol=1e-3)


@pytest.mark.parametrize(
    "spell",
    [str.lower, lambda key: f"{key:<8}", lambda key: f" {key}"],
    ids=["lowercase", "padded", "leading-blank"],
)
@pytest.mark.parametrize("compress", [False, True])
def test_stale_scale_cards_go_in_any_key_spelling(tmp_path, spell, compress):
    # The writers name "bzero" and "BZERO   " BZERO: a stale card spelled so
    # survived the drop and shifted every value read back by 32768.
    ints = torch.tensor([[7, 100, -5, 40000]], dtype=torch.int32)
    header = {spell("BITPIX"): 16, spell("BZERO"): 32768.0, spell("BSCALE"): 1.0}
    out = str(tmp_path / "out.fits")
    torchfits.write(out, ints, header=header, compress=compress)
    got = torchfits.read(out, hdu=1 if compress else 0)
    assert got.tolist() == ints.tolist()


@pytest.mark.parametrize(
    "spell",
    [str.lower, lambda key: f"{key:<8}", lambda key: f" {key}"],
    ids=["lowercase", "padded", "leading-blank"],
)
def test_stale_bscale_in_any_key_spelling_leaves_floats_unscaled(tmp_path, spell):
    # A quantized source header (BITPIX = 16 plus BSCALE) over physical
    # floats: a padded or lowercase BSCALE was replayed and doubled them.
    floats = torch.tensor([[1.5, 2.5, -3.0, 4.0]])
    header = {spell("BITPIX"): 16, spell("BSCALE"): 2.0, spell("BZERO"): 1.0}
    out = str(tmp_path / "out.fits")
    torchfits.write(out, floats, header=header)
    assert torchfits.read(out).tolist() == floats.tolist()
