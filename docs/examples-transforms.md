# Astronomical Transform Gallery

Visual demonstrations of contrast stretches, background estimation, normalizations, multi-band RGB synthesis, and tabular sigma-clipping transforms provided by `torchfits.transforms`.

For class signatures and parameter definitions, see the [Transforms API Reference](api-transforms.md).

---

## 1. Compound Astronomical Imaging Pipelines (`Compose`)

Raw astronomical imaging spans wide dynamic ranges (from faint diffuse emission at the sky noise floor to saturated stellar cores). A standard pipeline chains background subtraction, non-linear contrast stretching, and dynamic range normalization:

```python
import torchfits
from torchfits.transforms import (
    ArcsinhStretch,
    BackgroundSubtract,
    Compose,
    ZScaleNormalize,
)

# Read raw FITS image
image = torchfits.read_tensor("horsehead.fits", hdu=0).float()

# Chain background estimation, arcsinh contrast expansion, and IRAF-style ZScale
pipeline = Compose(
    [
        BackgroundSubtract(),
        ArcsinhStretch(a=0.1),
        ZScaleNormalize(),
    ]
)

# Process image tensor
processed = pipeline(image)

# Invert transform if needed
restored = pipeline.inverse(processed)
```

![Compound Pipeline: Background Subtraction → Arcsinh Stretch → ZScale Normalization](assets/gallery/image_compose_pipeline.png)

Image: the Horsehead nebula from the Digitized Sky Survey (STScI/AURA), as in
the astropy tutorials. The figure is made by
[`gallery_images.py`](published-examples/gallery_images.py).

Corresponding script: [`example_transforms.py`](published-examples/example_transforms.py).

---

## 2. Multi-Band Color Synthesis

Astronomical color images combine filter exposures into RGB. Two mappings ship in
`torchfits.transforms`:

- **`rgb`** — auto stretch, 1–7 bands, shortest wavelength first (`rgb(g, r, i)`).
- **`lupton_rgb`** — Astropy-parity Lupton asinh, reddest first (`lupton_rgb(r=i, g=r, b=g)`).

```python
import torchfits
from torchfits.transforms import rgb

g = torchfits.read_tensor("sdss_g.fits", hdu=0)
r = torchfits.read_tensor("sdss_r.fits", hdu=0)
i = torchfits.read_tensor("sdss_i.fits", hdu=0)

# Pretty default: MAD auto-scale, coupled asinh, sRGB
rgb_tensor = rgb(g, r, i)
print(f"Generated RGB tensor with shape: {rgb_tensor.shape}")  # [H, W, 3]
```

![Auto RGB on IC 3418, NGC 4438, JWST SMACS 0723, and HST OPAL Jupiter](assets/gallery/rgb_sky_collage.png)

Same stretch, four skies: [`example_rgb_sky.py`](published-examples/example_rgb_sky.py).
Images: IC 3418 and NGC 4438 from the DESI Legacy Imaging Surveys DR10
(legacysurvey.org); JWST NIRCam, SMACS 0723 (NASA, ESA, CSA, STScI; Early
Release Observations) through the CDS hips2fits service; HST WFC3/UVIS
Jupiter from the OPAL programme (GO 16266, PI A. Simon) through MAST.
Why auto instead of library-default Lupton on a faint tail:

![Auto rgb versus lupton_rgb defaults on IC 3418](assets/gallery/rgb_vs_lupton_dwarf.png)

HSC PDR3 files you already have use the same call: `rgb(g, r, i, z, y)`.
Nanomaggy or MJy/sr cubes pass `calibrated=True` (or `zeropoints=` for AB of 1 count).

### Lupton asinh (`lupton_rgb`)

The Lupton (2004) algorithm preserves color ratios across faint and bright regions
while preventing saturation burn-out in stellar cores. Argument order is reddest first:

```python
import torchfits
from torchfits.transforms import lupton_rgb

# Load aligned filter bands (e.g. SDSS i, r, g)
i_band = torchfits.read_tensor("sdss_i.fits", hdu=0)
r_band = torchfits.read_tensor("sdss_r.fits", hdu=0)
g_band = torchfits.read_tensor("sdss_g.fits", hdu=0)

# Map reddest filter (i) to Red, middle (r) to Green, bluest (g) to Blue
rgb_tensor = lupton_rgb(
    r=i_band,
    g=r_band,
    b=g_band,
    Q=8.0,
    stretch=0.15,
)
print(f"Generated RGB tensor with shape: {rgb_tensor.shape}")  # [H, W, 3]
```

![Lupton RGB synthesis from SDSS g/r/i filters](assets/gallery/lupton_rgb_sdss.png)

Images: Sloan Digital Sky Survey g, r and i frames, reprojected onto one grid
for the astropy visualization tutorial.

Corresponding script: [`example_lupton_rgb_sdss.py`](published-examples/example_lupton_rgb_sdss.py).

---

## 3. Time-Series & Light Curve Outlier Rejection

Photometric time series often contain non-Gaussian outliers caused by cosmic rays, satellite trails, flares, or instrumental glitches. The `torchfits.transforms` module provides symmetric and asymmetric sigma-clipping:

```python
import torch
from torchfits.transforms import AsymmetricSigmaClip, SigmaClip

# Sample photometric flux series
flux = torch.randn(100, dtype=torch.float32)

# Symmetric rejection for 1D series (dim=(-1,))
clipped_symmetric = SigmaClip(n_sigma=4.0, dim=(-1,))(flux)

# Asymmetric rejection: a wide lower limit keeps transit dips, a tight upper
# limit clips upward spikes (cosmic rays, glitches)
clipped_asymmetric = AsymmetricSigmaClip(n_low=5.0, n_high=3.0, dim=(-1,))(flux)
```

The figures below apply these two calls to a synthetic transit light curve
with upward spikes.

### Symmetric Sigma Clipping
![Light-curve symmetric sigma clipping](assets/gallery/lightcurve_sigma_clip.png)

### Asymmetric Sigma Clipping (keep transits, clip spikes)
![Light-curve asymmetric sigma clipping](assets/gallery/lightcurve_asymmetric_sigma_clip.png)

Corresponding scripts: [`example_time_series.py`](published-examples/example_time_series.py)
(a transit light curve written to and read back from a FITS table, then
clipped) and [`gallery_tables_lc.py`](published-examples/gallery_tables_lc.py)
(the figures).

---

## 4. FITS Header-Driven Linear Calibration

Table columns stored as scaled integers carry `TSCALn` / `TZEROn`
(physical = `TZERO + TSCAL × stored`). `FITSScaleColumns.from_header` reads
them from the table header and scales each column of a stored-value dict
(from another reader, or built by hand; `table.read` already applies them):

```python
import torch
from torchfits.transforms import FITSScaleColumns

# The table HDU's header, e.g. torchfits.read_header("catalog.fits", hdu=1)
hdr = {"TFIELDS": 1, "TTYPE1": "FLUX", "TFORM1": "J", "TSCAL1": 0.001, "TZERO1": 10.0}
scale = FITSScaleColumns.from_header(hdr)

stored = {"FLUX": torch.tensor([1000, 2000, 3000], dtype=torch.int32)}
physical = scale(stored)  # {"FLUX": tensor([11., 12., 13.], dtype=torch.float64)}
```

![FITS Scale Columns](assets/gallery/table_fits_scale_columns.png)

`FITSHeaderScale.from_header(hdr)` does the same for an image's `BSCALE` /
`BZERO`. Image data needs `read_tensor(..., raw_scale=True)` first: the
default reader already applies `BSCALE` / `BZERO`.

Corresponding script: [`gallery_tables_lc.py`](published-examples/gallery_tables_lc.py).

---

## 5. Batched Pipelines on the Device

Every transform takes a `(B, C, H, W)` batch and computes its statistics per
image and band (over `dim`, the trailing spatial dims by default), in one
pass, on whatever device the batch lives on — so the natural place for a
pipeline is right after the batch reaches the GPU:

```python
from torchfits.data import FitsImageDataset, make_loader
from torchfits.transforms import ArcsinhStretch, Compose, RobustNormalize

ds = FitsImageDataset("data/survey/*.fits", return_label=False)
pipeline = Compose([ArcsinhStretch(a=0.1), RobustNormalize()])
loader = make_loader(ds, batch_size=64, device="cuda", device_transform=pipeline)

for x in loader:  # (B, C, H, W), on the GPU and normalized
    ...  # no per-sample loop, no host synchronisation
```

Large frames (more than 131,072 pixels per image and band) take their
median/MAD/percentiles from a fixed, seeded subsample by default; pass
`exact=True` to any robust transform for the full-frame statistic. See
[Accuracy of the robust statistics](api-transforms.md#accuracy-of-the-robust-statistics).

---

## 6. Noise Augmentation

`IvarNoise` adds noise drawn from each pixel's own inverse variance
(`scale=1` doubles the variance) and updates `ivar` to match:

```python
import torch
from torchfits.transforms import Compose, IvarNoise, ZScaleNormalize

flux = 100.0 + torch.randn(8, 3, 64, 64)
batch = {"flux": flux, "ivar": torch.full_like(flux, 4.0)}

noisy = IvarNoise(0.5)(batch)  # noisy["ivar"] == 4 / (1 + 0.5**2) == 3.2
augment = Compose([IvarNoise(0.5), ZScaleNormalize()])  # noise, then normalize
model_input = augment(batch)
```

`IvarNoise` runs in the augmentation pipelines of
[`example_ml_survey_recipes.py`](published-examples/example_ml_survey_recipes.py).

To write your own transform, see
[Writing a custom transform](api-transforms.md#writing-a-custom-transform);
its runnable version is
[`example_custom_transform.py`](published-examples/example_custom_transform.py).
