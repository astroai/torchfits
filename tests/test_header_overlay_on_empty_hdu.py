"""A ``header=`` overlay on an image HDU without pixels, such as the usual
empty primary.

The overlay copied the HDU's pixels with ``to_tensor()``, which raises "No
file handle available" for a ``TensorHDU`` built from a header alone. So
``torchfits.write(HDUList([TensorHDU(header=...), ...]), header=...)``
failed, plain, compressed or with checksums, and so did ``insert_hdu`` /
``replace_hdu`` of such an HDU with ``header=``. 1.4.0 did the same.
"""

import pytest
import torch

import torchfits
from torchfits import Header
from torchfits.hdu import HDUList, TensorHDU

_IMAGE = torch.arange(6, dtype=torch.int16).reshape(2, 3)


@pytest.mark.parametrize("options", [{}, {"compress": True}, {"checksum": True}])
def test_an_overlay_on_an_empty_primary_is_written(tmp_path, options):
    out = str(tmp_path / "out.fits")
    hdul = HDUList(
        [
            TensorHDU(header=Header([("OBJECT", "M31", "")])),
            TensorHDU(_IMAGE, header={"X": 1}),
        ]
    )
    torchfits.write(out, hdul, header={"A": (1, "overlay")}, **options)
    header = torchfits.read_header(out, 0)
    assert (header["A"], header.card("A").comment) == (1, "overlay")
    assert header["OBJECT"] == "M31"
    assert header["NAXIS"] == 0
    assert torch.equal(torchfits.read(out, hdu=1), _IMAGE)


@pytest.mark.parametrize("how", ["insert", "replace"])
def test_an_empty_image_hdu_with_an_overlay_is_spliced_in(tmp_path, how):
    path = str(tmp_path / "f.fits")
    torchfits.write(path, [torch.zeros(2, 2), _IMAGE])
    empty = TensorHDU(header=Header([("EXTNAME", "EMPTY", "")]))
    if how == "insert":
        torchfits.insert_hdu(path, empty, index=1, header={"A": 1})
    else:
        torchfits.replace_hdu(path, 1, empty, header={"A": 1})
    # header= replaces the HDU's own header here (docs/api-core-io.md).
    header = torchfits.read_header(path, 1)
    assert (header["A"], header["NAXIS"]) == (1, 0)
    assert "EXTNAME" not in header
    assert torchfits.read_num_hdus(path) == (3 if how == "insert" else 2)
    if how == "insert":
        assert torch.equal(torchfits.read(path, hdu=2), _IMAGE)


_DECLARES_AXES = Header([("NAXIS", 2, ""), ("NAXIS1", 3, ""), ("NAXIS2", 2, "")])


@pytest.mark.parametrize("how", ["insert", "replace", "hdulist", "list"])
def test_the_header_written_decides_whether_an_empty_hdu_has_axes(tmp_path, how):
    # A header-only HDU whose header declares NAXIS = 2 has no pixels for
    # them and is refused. With header=, the header it is written with
    # decides: one that replaces its own (insert/replace) or sets NAXIS = 0
    # over it (write) declares no axes, yet the NAXIS = 2 of the header it
    # no longer carried refused the write.
    path = str(tmp_path / "f.fits")
    torchfits.write(path, [torch.zeros(2, 2), _IMAGE])
    empty = TensorHDU(header=_DECLARES_AXES)
    if how == "insert":
        torchfits.insert_hdu(path, empty, index=1, header={"A": 1})
    elif how == "replace":
        torchfits.replace_hdu(path, 1, empty, header={"A": 1})
    else:
        hdus = [empty, TensorHDU(_IMAGE)] if how == "hdulist" else [empty, _IMAGE]
        data = HDUList(hdus) if how == "hdulist" else hdus
        torchfits.write(path, data, header={"NAXIS": 0, "A": 1}, overwrite=True)
    header = torchfits.read_header(path, 0 if how in ("hdulist", "list") else 1)
    assert (header["A"], header["NAXIS"]) == (1, 0)


@pytest.mark.parametrize("how", ["insert", "replace", "hdulist"])
def test_an_empty_hdu_written_with_a_header_declaring_axes_is_refused(tmp_path, how):
    path = str(tmp_path / "f.fits")
    torchfits.write(path, [torch.zeros(2, 2), _IMAGE])
    empty = TensorHDU(header=Header([("A", 1, "")]))
    with pytest.raises(ValueError, match="NAXIS = 2"):
        if how == "insert":
            torchfits.insert_hdu(path, empty, index=1, header=_DECLARES_AXES)
        elif how == "replace":
            torchfits.replace_hdu(path, 1, empty, header=_DECLARES_AXES)
        else:
            hdul = HDUList([empty, TensorHDU(_IMAGE)])
            torchfits.write(path, hdul, header=_DECLARES_AXES, overwrite=True)
    assert torchfits.read_num_hdus(path) == 2


@pytest.mark.parametrize("key", ["NAXIS", "naxis", " NAXIS", "HIERARCH NAXIS"])
@pytest.mark.parametrize("how", ["hdulist", "compressed", "insert", "replace"])
def test_a_header_only_hdu_declaring_axes_in_any_spelling_is_refused(
    tmp_path, how, key
):
    # The NAXIS a header-only HDU declares is read as written: a "naxis" or
    # "HIERARCH NAXIS" card is the NAXIS card, yet only the plain spelling
    # was refused and the others wrote an HDU without the axes it declared
    # (1.4.0 did the same).
    path = str(tmp_path / "f.fits")
    torchfits.write(path, [torch.zeros(2, 2), _IMAGE])
    empty = TensorHDU(header=Header([(key, 3, "")]))
    with pytest.raises(ValueError, match="NAXIS = 3"):
        if how == "insert":
            torchfits.insert_hdu(path, empty, index=1)
        elif how == "replace":
            torchfits.replace_hdu(path, 1, empty)
        else:
            hdul = HDUList([empty, TensorHDU(_IMAGE)])
            torchfits.write(path, hdul, compress=how == "compressed", overwrite=True)
    assert torchfits.read_num_hdus(path) == 2


@pytest.mark.parametrize(
    "key", ["XTENSION", "xtension", "XTENSION ", "HIERARCH XTENSION"]
)
def test_a_compressed_header_only_primary_with_xtension_in_any_spelling(tmp_path, key):
    # A header-only first HDU whose header carries XTENSION is not the empty
    # primary the compressed writer may write it as, in any spelling of
    # XTENSION: an "xtension" card made it one, where "XTENSION" refused the
    # write (1.4.0 did the same).
    path = str(tmp_path / "f.fits")
    hdul = HDUList([TensorHDU(header=Header([(key, "IMAGE", "")])), TensorHDU(_IMAGE)])
    with pytest.raises(ValueError, match="header-only HDU cannot be tile-compr"):
        torchfits.write(path, hdul, compress=True)


@pytest.mark.parametrize("key", ["read", "NAXIS", "naxis", " NAXIS", "HIERARCH NAXIS"])
@pytest.mark.parametrize("how", ["image", "list", "hdulist"])
def test_a_compressed_image_under_a_header_saying_naxis_0_is_written(
    tmp_path, how, key
):
    # A header copied from an MEF's empty primary (read_header(mef, 0))
    # says NAXIS = 0. A compressed write took the image written with it for
    # an empty primary to skip, and wrote a file without the image (1.4.0
    # did the same for the plain spelling).
    if key == "read":
        src = str(tmp_path / "mef.fits")
        primary = TensorHDU(header=Header([("OBJECT", "M31", "")]))
        torchfits.write(src, HDUList([primary, TensorHDU(_IMAGE)]))
        header = torchfits.read_header(src, 0)
    else:
        header = Header([(key, 0, "")])
    out = str(tmp_path / "out.fits")
    if how == "image":
        torchfits.write(out, _IMAGE, header=header, compress=True)
    elif how == "list":
        torchfits.write(out, [_IMAGE, _IMAGE], header=header, compress=True)
    else:
        hdul = HDUList([TensorHDU(_IMAGE, header=header)])
        torchfits.write(out, hdul, compress=True)
    n = torchfits.read_num_hdus(out)
    images = [torchfits.read(out, hdu=i) for i in range(1, n)]
    assert len(images) == (2 if how == "list" else 1)
    assert all(torch.equal(image, _IMAGE) for image in images)
