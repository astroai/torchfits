"""``torchfits.table.group_members``: the FITS grouping convention (FN-14)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits


def _image(value: float, **cards):
    return torchfits.TensorHDU(
        torch.full((2, 3), value), header=torchfits.Header(cards)
    )


def _grouping(path, rows, **kwargs):
    columns = {
        "MEMBER_XTENSION": np.array([r[0] for r in rows], dtype="S8"),
        "MEMBER_NAME": np.array([r[1] for r in rows], dtype="S16"),
        "MEMBER_VERSION": np.array([r[2] for r in rows], dtype=np.int32),
        "MEMBER_POSITION": np.array([r[3] for r in rows], dtype=np.int32),
        "MEMBER_LOCATION": np.array([r[4] for r in rows], dtype="S64"),
        "MEMBER_URI_TYPE": np.array([r[5] for r in rows], dtype="S3"),
    }
    with torchfits.table.writer(
        str(path), extname="GROUPING", append=True, **kwargs
    ) as w:
        w.write(columns)


@pytest.fixture
def files(tmp_path):
    main = tmp_path / "obs" / "main.fits"
    main.parent.mkdir()
    torchfits.write(
        str(main),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(header=torchfits.Header({"OBJECT": "M31"})),
                _image(1.0, EXTNAME="SCI", EXTVER=1),
                _image(2.0, EXTNAME="SCI", EXTVER=2),
                _image(3.0, EXTNAME="ERR"),
            ]
        ),
    )
    other = tmp_path / "calib" / "flat.fits"
    other.parent.mkdir()
    torchfits.write(
        str(other),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(header=torchfits.Header({})),
                _image(9.0, EXTNAME="FLAT"),
            ]
        ),
    )
    _grouping(
        main,
        [
            # by name and version (a stale position the name overrides)
            ("IMAGE", "SCI", 2, 7, "", ""),
            # by position only
            ("IMAGE", "", 0, 4, "", ""),
            # in another file, relative to this one
            ("IMAGE", "FLAT", 0, 0, "../calib/flat.fits", "URL"),
            # remote: not opened, the position is used
            ("BINTABLE", "CAT", 1, 2, "https://example.org/cat.fits", "URL"),
        ],
    )
    return main, other


def test_members_resolve_to_path_and_hdu(files):
    main, other = files
    members = torchfits.table.group_members(str(main))
    assert [(m.path, m.hdu) for m in members] == [
        (str(main), 2),
        (str(main), 3),
        (str(other), 1),
        ("https://example.org/cat.fits", 1),
    ]
    first = members[0]
    assert (first.xtension, first.name, first.version, first.position) == (
        "IMAGE",
        "SCI",
        2,
        7,
    )
    assert members[1].name is None and members[1].location is None
    assert members[2].uri_type == "URL"
    # Each resolved member reads as that HDU.
    assert torchfits.read(first.path, hdu=first.hdu).flatten()[0] == 2.0
    assert torchfits.read(members[1].path, hdu=members[1].hdu).flatten()[0] == 3.0
    assert torchfits.read(members[2].path, hdu=members[2].hdu).flatten()[0] == 9.0


def test_hdu_argument_and_not_a_grouping_table(files, tmp_path):
    main, _ = files
    assert len(torchfits.table.group_members(main, hdu=4)) == 4
    plain = tmp_path / "plain.fits"
    torchfits.table.write(str(plain), {"A": np.arange(3)})
    with pytest.raises(ValueError, match="not a grouping table"):
        torchfits.table.group_members(str(plain), hdu=1)


def test_unknown_uri_type_is_refused(tmp_path):
    path = tmp_path / "g.fits"
    torchfits.write(str(path), torchfits.HDUList([_image(0.0)]))
    _grouping(path, [("IMAGE", "X", 1, 0, "x.fits", "ARK")])
    with pytest.raises(ValueError, match="only 'URL' locations"):
        torchfits.table.group_members(str(path))
