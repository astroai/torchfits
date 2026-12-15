"""Example: Lupton et al. (2004) asinh RGB from reprojected SDSS g/r/i images.

The function signature is ``lupton_rgb(r, g, b)``. Astropy convention maps
the reddest band (i) to the R channel, so we pass ``r=i, g=r, b=g``.
The sample images ship as ``.fits.bz2``, which torchfits reads directly (the
wheels are built with bzip2 support; a source build without libbz2 raises an
error that says so). Skips cleanly if the samples aren't cached (fetch via
``bash scripts/fetch_example_samples.sh``).

Data: Sloan Digital Sky Survey (SDSS) g, r and i frames in nanomaggies,
reprojected onto one grid for the astropy visualization tutorial
(data.astropy.org).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples._sample_data import try_ensure_sample  # noqa: E402

import torch  # noqa: E402

import torchfits  # noqa: E402
from torchfits.transforms.rgb import write_rgb_image  # noqa: E402
from torchfits.transforms import lupton_rgb  # noqa: E402


def main() -> int:
    bands = {}
    for band in ("g", "r", "i"):
        p = try_ensure_sample(f"sdss_lupton_{band}")
        if p is None:
            print(
                f"SKIP: sample 'sdss_lupton_{band}' not cached. "
                "Fetch via: bash scripts/fetch_example_samples.sh"
            )
            return 0
        bands[band] = p

    g = torchfits.read_tensor(str(bands["g"]), hdu=0).float()
    r = torchfits.read_tensor(str(bands["r"]), hdu=0).float()
    i = torchfits.read_tensor(str(bands["i"]), hdu=0).float()

    print(f"bands: g={tuple(g.shape)} r={tuple(r.shape)} i={tuple(i.shape)}")

    # stretch=0.15: this SDSS sample's object fluxes sit near ~0.1–1 nanomaggies;
    # Astropy tutorials often use 0.5, but that leaves this field near-black in a
    # browser. The mapping itself is Astropy-parity: r=i (reddest → R), g=r, b=g.
    rgb = lupton_rgb(r=i, g=r, b=g, Q=8.0, stretch=0.15)
    luma = (rgb.clamp(0, 1) * 255).mean(dim=-1)
    print(
        f"lupton_rgb: shape={tuple(rgb.shape)} "
        f"min={float(rgb.min()):.3f} max={float(rgb.max()):.3f} "
        f"mean={float(luma.mean()):.1f} p90={float(torch.quantile(luma, 0.90)):.1f}"
    )
    if float(luma.mean()) < 8.0 or float(torch.quantile(luma, 0.90)) < 20.0:
        raise RuntimeError(
            "lupton_rgb SDSS PNG looks near-black — refuse to write gallery asset"
        )

    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "lupton_rgb_sdss.png"
    write_rgb_image(str(png_path), rgb)
    print(f"wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
