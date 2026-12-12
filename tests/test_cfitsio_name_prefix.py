"""Names are classified by the prefix CFITSIO itself reads (cfileio.c).

``ffinit`` (create) and ``ffopen`` (open) skip leading spaces -- ``' '`` only,
a tab is part of the name -- and a create then reads at most one ``!`` and the
spaces after it. torchfits skipped any whitespace and every ``!``, so a tab or
a second ``!`` before ``scheme://`` made a local name a URL, and the native
writers replaced a file other than the one CFITSIO names.
"""

from __future__ import annotations

import os
import shutil

import pytest
import torch

import torchfits


def _plant(tmp_path, name, n):
    """A FITS file of ``n`` ones at the literal relative path ``name``."""
    src = tmp_path / "src.fits"
    torchfits.write(str(src), torch.ones(n), overwrite=True)
    parent = os.path.dirname(name)
    if parent:
        os.makedirs(parent, exist_ok=True)
    shutil.copyfile(src, name)


@pytest.mark.parametrize(
    "name",
    ["\thttp://127.0.0.1/x.fits", "!!http://127.0.0.1/x.fits", "! !zz://host/a.fits"],
)
def test_a_name_without_a_leading_scheme_reads_the_local_file(
    tmp_path, monkeypatch, name
):
    # CFITSIO opens these literally (no scheme starts the name after its
    # prefix): they were refused as loopback http:// or unknown zz:// URLs.
    monkeypatch.chdir(tmp_path)
    _plant(tmp_path, name, 3)
    assert torchfits.read(name).tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("name", ["\t!x.fits", "\thttp://127.0.0.1/x.fits"])
def test_header_edit_of_a_name_cfitsio_opens_literally(tmp_path, monkeypatch, name):
    # A tab before '!' or a scheme is part of the name: update_header refused
    # these as a clobber prefix and as a non-local URL.
    monkeypatch.chdir(tmp_path)
    _plant(tmp_path, name, 2)
    torchfits.update_header(name, {"PROBE": 7})
    assert torchfits.read_header(name)["PROBE"] == 7


@pytest.mark.parametrize(
    "spelling, overwrite, written",
    [
        ("!!f.fits", True, "!f.fits"),
        ("\tf.fits", True, "\tf.fits"),
        ("\t!f.fits", False, "\t!f.fits"),
    ],
)
def test_native_writer_writes_the_file_cfitsio_names(
    tmp_path, monkeypatch, spelling, overwrite, written
):
    # "!!f.fits" and "\tf.fits" with overwrite replaced f.fits, and
    # "\t!f.fits" was refused as a clobber; CFITSIO names the file after one
    # '!' and leading spaces, and nothing else.
    import torchfits._C as cpp

    monkeypatch.chdir(tmp_path)
    _plant(tmp_path, "f.fits", 2)
    _plant(tmp_path, "!f.fits", 3)
    cpp.write_fits_file(spelling, [{"data": torch.ones(5)}], overwrite, False)
    assert torchfits.read("f.fits").shape == (2,)
    assert torchfits.read(written).shape == (5,)
