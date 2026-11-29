"""PF-4: repeated small reads replay a resolved plan instead of full dispatch."""

from __future__ import annotations

import os

import pytest
import torch

import torchfits
import torchfits._C as native
from torchfits._io_engine import _read_pipeline, caches
from torchfits.vos_uri import is_vos_path


@pytest.fixture(autouse=True)
def _fresh_caches():
    torchfits.clear_file_cache()
    yield
    torchfits.clear_file_cache()


def _write(path, data):
    torchfits.write(str(path), data, overwrite=True)


def _forbid_dispatch(monkeypatch):
    def boom(**_kwargs):
        raise AssertionError("full read dispatcher ran on a planned read")

    monkeypatch.setattr(_read_pipeline, "read_unified", boom)


def test_repeated_plain_read_skips_full_dispatch(tmp_path, monkeypatch):
    path = str(tmp_path / "tiny.fits")
    data = torch.arange(100, dtype=torch.float32).reshape(10, 10)
    _write(path, data)

    assert torch.equal(torchfits.read(path), data)  # resolves and records
    assert (path, 0, "auto", "auto") in caches.small_read_plans

    _forbid_dispatch(monkeypatch)
    again = torchfits.read(path)
    assert torch.equal(again, data)
    # A distinct tensor each call, never a shared cached buffer.
    again[0, 0] = -1.0
    assert torchfits.read(path)[0, 0] == 0.0


def test_dataset_style_read_is_planned(tmp_path, monkeypatch):
    path = str(tmp_path / "img.fits")
    data = torch.randn(16, 16)
    _write(path, data)
    torchfits.read(path, hdu=0, mode="image", device="cpu", mmap=True)
    _forbid_dispatch(monkeypatch)
    out = torchfits.read(path, hdu=0, mode="image", device="cpu", mmap=True)
    assert torch.equal(out, data)


def test_plan_retired_by_torchfits_rewrite(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    torchfits.read(path)
    _write(path, torch.ones(6, 3, dtype=torch.float64))
    out = torchfits.read(path)
    assert out.shape == (6, 3) and out.dtype == torch.float64
    assert torch.equal(out, torch.ones(6, 3, dtype=torch.float64))


def test_plan_retired_when_generation_changes(tmp_path, monkeypatch):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    (generation, _mmap) = caches.small_read_plans[(path, 0, "auto", "auto")]

    calls = []
    real = _read_pipeline.read_unified

    def counting(**kwargs):
        calls.append(kwargs["path"])
        return real(**kwargs)

    monkeypatch.setattr(_read_pipeline, "read_unified", counting)
    native.clear_shared_read_meta_cache()  # rotates the native generation
    assert native.shared_meta_generation(path) != generation
    assert torch.equal(torchfits.read(path), torch.zeros(4, 4))
    assert calls == [path]


def test_plan_falls_back_to_typed_errors(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    os.unlink(path)
    with pytest.raises(FileNotFoundError):
        torchfits.read(path)
    assert (path, 0, "auto", "auto") not in caches.small_read_plans


def test_table_hdu_is_never_planned(tmp_path):
    path = str(tmp_path / "cat.fits")
    torchfits.write(path, {"A": torch.arange(5)}, overwrite=True)
    for _ in range(2):
        out = torchfits.read(path, hdu=1)
        assert torch.equal(out["A"], torch.arange(5))
    assert not any(key[0] == path for key in caches.small_read_plans)


def test_non_default_options_take_full_dispatch(tmp_path, monkeypatch):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    torchfits.read(path, fp16=True)
    assert torchfits.read(path, fp16=True).dtype == torch.float16
    out, header = torchfits.read(path, return_header=True)
    assert out.shape == (4, 4) and header["NAXIS"] == 2
    assert all(key == (path, 0, "auto", "auto") for key in caches.small_read_plans)


def test_clear_file_cache_drops_plans(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(2, 2))
    torchfits.read(path)
    assert caches.small_read_plans
    torchfits.clear_file_cache()
    assert not caches.small_read_plans


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("vos:user/x.fits", True),
        ("VOS://cadc.nrc.ca~vault/x.fits", True),
        ("vault:x.fits", True),
        ("vos:", False),
        ("vault:", False),
        (" vos:user/x.fits", False),
        ("vos:user/x.fits ", False),
        ("vos:user/a b.fits", False),
        ("vos:user/a\tb.fits", False),
        ("/data/vos/x.fits", False),
        ("x.fits", False),
        ("", False),
    ],
)
def test_is_vos_path_contract(path, expected):
    assert is_vos_path(path) is expected
