"""``hdu.data[...]`` reads a 1-D image (a spectrum) like ``torchfits.read``.

The lazy ``DataView`` refused every index on an image with one axis, even
``data[...]``, so a spectrum could not be read through ``torchfits.open``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

fits = pytest.importorskip("astropy.io.fits")


def _spectrum(path, data, **cards):
    hdu = fits.PrimaryHDU(data)
    for key, value in cards.items():
        hdu.header[key] = value
    hdu.writeto(path)
    return str(path)


@pytest.fixture
def spectrum(tmp_path):
    return _spectrum(tmp_path / "s.fits", np.arange(10, dtype=np.int16))


@pytest.mark.parametrize(
    "index, expected",
    [
        (slice(2, 5), [2, 3, 4]),
        (Ellipsis, list(range(10))),
        (slice(None), list(range(10))),
        ((slice(1, 3),), [1, 2]),
        ((Ellipsis,), list(range(10))),
        (slice(-3, None), [7, 8, 9]),
        (slice(8, 20), [8, 9]),
        (3, [3]),
        (-1, [9]),
        (slice(5, 2), []),
    ],
)
def test_index_selects_the_range(spectrum, index, expected):
    with torchfits.open(spectrum) as hdul:
        view = hdul[0].data
        out = view[index]
        assert view.shape == (10,)
        assert out.dtype == torch.int16 == view.dtype
        assert out.shape == (len(expected),)
        assert out.tolist() == expected


@pytest.mark.parametrize("index", [(slice(0, 2), slice(0, 1)), (0, 0)])
def test_two_indices_on_one_axis_raise(spectrum, index):
    with torchfits.open(spectrum) as hdul:
        with pytest.raises(ValueError, match="1-D image takes one index"):
            hdul[0].data[index]


@pytest.mark.parametrize("index", [10, -11])
def test_an_index_past_the_end_raises(spectrum, index):
    with torchfits.open(spectrum) as hdul:
        with pytest.raises(IndexError):
            hdul[0].data[index]


def test_a_step_raises(spectrum):
    with torchfits.open(spectrum) as hdul:
        with pytest.raises(ValueError, match="step=1"):
            hdul[0].data[::2]


@pytest.mark.parametrize(
    "data, cards, dtype",
    [
        (np.arange(10, dtype=np.int16), {"BSCALE": 2.0, "BZERO": 1.0}, torch.float32),
        (np.arange(10, dtype=np.int16), {"BLANK": 4}, torch.float32),
        (np.arange(10, dtype=np.int32), {"BSCALE": 0.5}, torch.float64),
        (np.arange(10, dtype=np.uint16), {}, torch.uint16),
        (np.linspace(0, 1, 10, dtype=np.float64), {}, torch.float64),
    ],
)
def test_values_match_read(tmp_path, data, cards, dtype):
    path = _spectrum(tmp_path / "v.fits", data, **cards)
    full = torchfits.read(path, hdu=0)
    with torchfits.open(path) as hdul:
        view = hdul[0].data
        assert view.dtype == dtype == full.dtype
        for index in (Ellipsis, slice(2, 7)):
            out = view[index]
            want = full[index]
            assert out.dtype == want.dtype
            torch.testing.assert_close(out, want, equal_nan=True, rtol=0, atol=0)


def test_blank_reads_as_nan(tmp_path):
    path = _spectrum(tmp_path / "b.fits", np.arange(10, dtype=np.int16), BLANK=4)
    with torchfits.open(path) as hdul:
        out = hdul[0].data[3:6]
    assert torch.isnan(out[1])
    assert out[[0, 2]].tolist() == [3.0, 5.0]


def test_tile_compressed_spectrum(tmp_path):
    data = np.arange(1000, dtype=np.int32)
    path = tmp_path / "c.fits"
    fits.HDUList(
        [fits.PrimaryHDU(), fits.CompImageHDU(data, compression_type="RICE_1")]
    ).writeto(path)
    with torchfits.open(str(path)) as hdul:
        view = hdul[1].data
        assert view.shape == (1000,)
        out = view[100:350]
    assert out.tolist() == list(range(100, 350))


def test_a_cube_and_an_image_keep_their_windows(tmp_path):
    image = _spectrum(tmp_path / "i.fits", np.arange(12, dtype=np.int16).reshape(3, 4))
    cube = _spectrum(
        tmp_path / "q.fits", np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    )
    with torchfits.open(image) as hdul:
        assert hdul[0].data[1:3, 0:2].tolist() == [[4, 5], [8, 9]]
        assert hdul[0].data[0].tolist() == [[0, 1, 2, 3]]
    with torchfits.open(cube) as hdul:
        assert tuple(hdul[0].data[1:2, 0:2].shape) == (2, 1, 2)


def test_an_hdu_without_data_names_it(tmp_path):
    path = tmp_path / "h.fits"
    fits.PrimaryHDU().writeto(path)
    with torchfits.open(str(path)) as hdul:
        view = hdul[0].data
        if view is None:
            pytest.skip("no DataView for an HDU without data")
        with pytest.raises(ValueError, match="no data"):
            view[...]
