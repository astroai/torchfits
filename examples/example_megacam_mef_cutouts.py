"""Example: cutouts from a real multi-extension CFHT MegaCam exposure.

Scans ``benchmarks_data/cfht_megacam`` for ``*.fits.fz`` (tile-compressed MEF)
files, lists the first one (one image HDU per CCD, ``EXTNAME`` ``ccd00``,
``ccd01``, ...: 36 CCDs in older exposures, 40 in recent ones) and reads a
64x64 cutout from the centre of each of the first three CCDs. Skips cleanly if
none are present — fetch via ``bash scripts/fetch_cfht_megacam_sample.sh``.

Data: CFHT MegaCam exposures (Canada-France-Hawaii Telescope) from the
Canadian Astronomy Data Centre (CADC).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._sample_data import megacam_dir  # noqa: E402

import torchfits  # noqa: E402


def main() -> int:
    files = sorted(megacam_dir().glob("*.fits.fz"))
    if not files:
        print(
            "SKIP: no MegaCam samples in benchmarks_data/cfht_megacam. "
            "Fetch via: bash scripts/fetch_cfht_megacam_sample.sh"
        )
        return 0

    path = files[0]
    print(f"file: {path.name}")
    with torchfits.open(str(path)) as hdul:
        hdul.info()
        # Shapes come from the headers; no pixels are decompressed here.
        ccds = [
            (i, hdu.header.get("EXTNAME"), tuple(hdu.data.shape))
            for i, hdu in enumerate(hdul)
            if hasattr(hdu.data, "shape") and len(hdu.data.shape) == 2
        ]

    # Box centred on the CCD: raw MegaCam CCDs have overscan strips along their
    # edges, so a box at the origin would be partly bias, not sky.
    for i, extname, (h, w) in ccds[:3]:
        x1, y1 = w // 2 - 32, h // 2 - 32
        cutout = torchfits.read_subset(
            str(path), hdu=i, x1=x1, y1=y1, x2=x1 + 64, y2=y1 + 64
        )
        print(
            f"  hdu[{i}] {extname}: cutout at x={x1}, y={y1} "
            f"shape={tuple(cutout.shape)} dtype={cutout.dtype}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
