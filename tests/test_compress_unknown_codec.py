"""An unknown ``compress=`` codec is refused up front as a ``ValueError``.

``write()`` validated every tile-compression keyword but the codec name, so
``compress="FOO"`` reached CFITSIO and came back as ``RuntimeError("Failed
to write FITS file ...: Unsupported compression algorithm: FOO")``. The
refusal is a ``ValueError`` like the other compression refusals, and still
a ``RuntimeError`` for code written against the old error.
"""

from __future__ import annotations

import pytest
import torch

import torchfits
from torchfits._io_engine import _tile_compression


def _refused():
    return pytest.raises(ValueError, match=r"unsupported compress='FOO'; choose from")


def test_write_refuses_an_unknown_codec(tmp_path):
    path = tmp_path / "a.fits"
    with _refused() as info:
        torchfits.write(str(path), torch.ones(4, 4), compress="FOO")
    assert isinstance(info.value, RuntimeError)
    assert not path.exists()


@pytest.mark.parametrize("op", ["insert", "replace"])
def test_hdu_edits_refuse_an_unknown_codec(tmp_path, op):
    path = str(tmp_path / "a.fits")
    torchfits.write(path, [torch.zeros(2, 2), torch.ones(2, 2)])
    before = open(path, "rb").read()
    with _refused():
        if op == "insert":
            torchfits.insert_hdu(path, torch.ones(3, 3), index=1, compress="FOO")
        else:
            torchfits.replace_hdu(path, 1, torch.ones(3, 3), compress="FOO")
    assert open(path, "rb").read() == before


def test_image_writer_refuses_an_unknown_codec(tmp_path):
    path = tmp_path / "a.fits"
    with _refused() as info:
        torchfits.image.writer(str(path), (4, 4), "float32", compress="FOO")
    assert isinstance(info.value, RuntimeError)
    assert tmp_path.is_dir() and not path.exists()


@pytest.mark.parametrize("name", ["rice", " gzip_2 ", "H", "none"])
def test_codec_aliases_are_still_accepted(tmp_path, name):
    path = str(tmp_path / "a.fits")
    image = torch.arange(32 * 32, dtype=torch.int16).reshape(32, 32)
    torchfits.write(path, image, compress=name)
    hdu = 0 if name == "none" else 1  # a tile-compressed image follows a primary
    assert torch.equal(torchfits.read(path, hdu=hdu), image)


def test_the_codec_list_names_every_alias_target():
    assert set(_tile_compression._CODECS) == set(
        _tile_compression._ALGORITHM_ALIASES.values()
    )
