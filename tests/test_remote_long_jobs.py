"""Files on servers in jobs that run for a long time: downloads that begin again,
connections that the server has closed, thousands of files, and forked workers."""

from __future__ import annotations

import pytest

import torchfits
from _web import image


# --- downloads that begin again ------------------------------------------------------


@pytest.mark.parametrize("has_conditions", [True, False])
@pytest.mark.parametrize("is_longer", [True, False])
def test_a_download_has_one_version(web, monkeypatch, has_conditions, is_longer):
    """A server that does not know If-Range sends the rest of another version."""
    web.has_conditions = has_conditions
    web.files["a.fits"] = image(1, 700)
    web.cut = lambda path: 1_300_000
    monkeypatch.setenv("TORCHFITS_FETCH_RETRIES", "0")
    with pytest.raises(OSError, match="short download"):
        torchfits.stage(web.url("a.fits"))
    web.files["a.fits"] = image(2, 700 + is_longer)
    web.cut = lambda path: None
    [name] = torchfits.stage(web.url("a.fits"))
    assert torchfits.read(name).unique().tolist() == [2]
    # Without a change, it goes on where it was.
    web.files["b.fits"] = image(3, 700)
    web.cut = lambda path: 1_300_000
    with pytest.raises(OSError, match="short download"):
        torchfits.stage(web.url("b.fits"))
    web.cut = lambda path: None
    [name] = torchfits.stage(web.url("b.fits"))
    assert torchfits.read(name).unique().tolist() == [3]
    assert web.log[-1] == ("b.fits", 206, 1_300_000)
