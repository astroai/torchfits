# Machine Learning with FITS

Training deep learning models directly on astronomical FITS files with native PyTorch datasets, astronomical preprocessing transforms, and high-throughput multi-worker loaders.

For full API signatures, see the [Data Module Reference](api-data.md) and [Transforms Reference](api-transforms.md).

---

## Why Train Directly on FITS?

Traditional computer vision pipelines often convert astronomical images into 8-bit PNGs or JPEGs before training. For scientific astronomy and astrophysics, training directly on raw FITS tensors provides crucial advantages:

1. **Full Dynamic Range:** Preserves 16-bit and 32-bit floating-point dynamic ranges (from faint $28^{\text{th}}$ magnitude diffuse sky emissions to bright saturated stars) rather than clipping into $[0, 255]$.
2. **True Sky Noise Statistics:** Retains Gaussian and Poisson background noise profiles, including negative sky-subtracted pixel counts essential for unbiased flux measurement.
3. **Multi-Band & Multi-Channel Stacks:** Seamlessly handles arbitrary filter combinations ($u, g, r, i, z, Y, J, H, K$, narrowband emission lines, variance maps, and bitmasks) as multi-channel $[C, H, W]$ tensors.
4. **Zero Intermediate Disk Footprint:** Eliminates the need to export terabytes of PNG derivatives before training.

---

## Case Study 1: Galaxy Morphology Classification (Galaxy Zoo + Legacy Survey) {#galaxy-zoo-morphology}

Train a convolutional neural network on real astronomical survey data: Galaxy Zoo 1 morphology labels matched with multi-band FITS cutouts from the DESI Legacy Imaging Surveys.

| Step | Source Data & Purpose |
|---|---|
| **Catalog Labels** | [Galaxy Zoo 1 DR table2](https://data.galaxyzoo.org/) (`RA`, `DEC`, `SPIRAL`, `ELLIPTICAL`, `UNCERTAIN`) |
| **Image Cutouts** | [DESI Legacy Survey `fits-cutout`](https://www.legacysurvey.org/viewer/fits-cutout) ($g, r, z$ bands, $64 \times 64$ pixels) |

```bash
# Fetch sample Galaxy Zoo catalog and download Legacy Survey cutouts
bash scripts/fetch_example_samples.sh
python examples/example_ml_galaxyzoo_legacy.py
```

### 1. Preprocessing Pipeline & Dataset Setup

```python
import torch
import torchfits
from torchfits.data import FitsImageDataset, make_loader
from torchfits.transforms import (
    ArcsinhStretch,
    BackgroundSubtract,
    Compose,
    ZScaleNormalize,
)


# Compose also accepts plain callables: they are called as t(x), without
# mask= and without an inverse. Use a top-level def rather than a lambda so
# DataLoader workers can pickle the pipeline.
def nan_to_zero(x):
    return torch.nan_to_num(x, nan=0.0)


# 1. Define astronomical preprocessing pipeline
transform = Compose(
    [
        nan_to_zero,  # Replace off-footprint survey boundary NaNs
        BackgroundSubtract(),  # Estimate and subtract local sky background
        ArcsinhStretch(a=0.1),  # Reveal faint spiral arm features
        ZScaleNormalize(),  # Map pixel dynamic range to standard normal scale
    ]
)

# 2. Build Dataset over downloaded survey cutouts
dataset = FitsImageDataset(
    file_paths,
    hdu=0,
    labels=target_labels,  # 0: Spiral, 1: Elliptical
    transform=transform,
)

# 3. Create high-throughput multi-worker DataLoader
loader = make_loader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)
```

### 2. PyTorch Training Loop

```python
# Simple Convolutional Classifier for 64x64 galaxy stamps
class GalaxyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = torch.nn.Linear(64 * 4 * 4, 2)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


model = GalaxyClassifier().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

# Training epoch
model.train()
for batch_images, batch_labels in loader:
    images = batch_images.cuda()
    labels = batch_labels.cuda()

    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
```

![Lupton RGB sample of Legacy Survey galaxy cutouts](assets/gallery/ml_gz_class_grid.png)

Corresponding script: [`example_ml_galaxyzoo_legacy.py`](published-examples/example_ml_galaxyzoo_legacy.py).

---

## Case Study 2: Conservative MegaCam Denoising {#megacam-cosmic-ray-cleaning}

Train a compact U-Net on real CFHT MegaCam darks, test it on a separate dark exposure, and transfer it conservatively to science windows. The science path repairs only isolated sharp positive pixels, so it does not overwrite stars and galaxies with the blank-field prediction.

```bash
bash scripts/fetch_cfht_megacam_sample.sh
bash scripts/fetch_cfht_calib_frames.sh
python examples/example_megacam_cr_denoise.py \
  --mode dark \
  --compare-astroscrappy
```

The final dark exposure is reserved as a real test-set frame. The output reports
held-out-dark RMS and CR-like suppression, science source/background
preservation diagnostics, and—when Astro-SCRAPPY is installed—the same
measurements for a classical baseline. Astro-SCRAPPY is optional and is not a
`torchfits` dependency.

The generated gallery is an artifact-focused 512x512 crop selected for its
CR-like pixel count, not a claim that the scene is a stellar cluster. Display
panels use percentile stretches, while the Markdown and JSON reports contain
the quantitative diagnostics. A “CR removed” percentage refers to pixels that
were flagged by the before-image heuristic and are no longer flagged by that
same heuristic after cleaning; it is not supervised detection accuracy.

For the implementation rationale, limitations, output files, and full
end-to-end walkthrough, see the [Denoise Pipeline Case Study](denoise-pipeline.md).

Corresponding script: [`example_megacam_cr_denoise.py`](published-examples/example_megacam_cr_denoise.py).

---

## Case Study 3: Survey Mosaic Cutout Pipelines (CFHT MegaPipe) {#survey-mosaic-cutouts-cfht-megapipe}

Extracting thousands of small postage stamps from multi-gigabyte survey mosaics (e.g. CFHTLS D1 IQ MegaPipe stacks: $\sim 20{,}000 \times 21{,}000$ pixels, uncompressed `float32`, $\sim 1.74\text{ GB/band}$).

```bash
# Fetch CFHT MegaPipe survey mosaic
bash scripts/fetch_cfht_megapipe_sample.sh
python examples/example_megapipe_cutout_collage.py
```

### Benchmarking Cutout Performance

`torchfits.open_subset_reader` maps the uncompressed data segment once and
performs row-level slicing and endian swapping into PyTorch tensors, so a
training loop does not reopen the mosaic on every stamp. Time a given mosaic
on your host with `examples/example_megapipe_cutout_collage.py`; published
MegaCam cutout CSVs under `docs/assets/bench/` are 40 Rice CCD stamps, not
this 1.74 GB stack.

![MegaPipe multi-band cutout collage](assets/gallery/megapipe_cutout_collage.png)

Corresponding script: [`example_megapipe_cutout_collage.py`](published-examples/example_megapipe_cutout_collage.py).

---

## Dataset Selection Guide {#choosing-a-dataset}

The `torchfits.data` module provides specialized PyTorch `Dataset` implementations tailored for astronomical data structures:

| Dataset Class | Input Source | Primary Use Case | Output Item Shape |
|---|---|---|---|
| `FitsImageDataset` | File paths or glob pattern (`"*.fits"`) | 2D/3D images, multi-band stacks, supervised vision models | `(tensor, label)`; label is `tensor(0)` without `labels=`/`label_key=`; `tensor` alone with `return_label=False` |
| `FitsCutoutDataset` | Mosaic path + list of coordinate bounding boxes | On-the-fly stamp extraction from large survey images | `cutout_tensor` |
| `FitsCubeDataset` | 3D datacubes (radio/IFU/spectral) | Spectral line classification, velocity channel modeling | `(slice_tensor, label)`; same label rules as `FitsImageDataset` |
| `FitsSpectrumDataset` | 1D FITS tables or spectral arrays | Stellar/galactic spectral classification (e.g. DESI/SDSS) | `{"flux", …}` dict; `(dict, label)` with `labels=` or `label_key=` |
| `FitsTableDataset` | FITS binary/ASCII table | Tabular catalog features in RAM for ML models | `(row_dict, label)`; label is `tensor(0)` without `labels=`; `row_dict` alone with `return_label=False` |
| `FitsTableIterableDataset` | Massive multi-million row table | Out-of-core streaming iteration without loading to RAM | `row_dict` |
| `FitsImageIterableDataset` | Sharded list of 100k+ files | Distributed training across cluster filesystems | `tensor`; `(tensor, label)` with `labels=` or `label_key=` |

---

## Case Study 4: One Pipeline, Every Product {#ml-full-pipeline}

[`example_ml_training_loop.py`](published-examples/example_ml_training_loop.py) builds a small survey on disk — multi-band cutouts, 1D spectra, an IFU cube, a catalog — and trains a CNN on it. It is the shortest complete path from FITS files to a training step, and it exercises the mask, IVAR and data-state machinery end to end.

```bash
python examples/example_ml_training_loop.py
```

### 1. Build a multi-band dataset from extension names

```python
from torchfits.data import FitsImageDataset, discover_bands

for info in discover_bands("cutout_000.fits"):
    print(info.name, info.role, info.shape, info.zeropoint)
# G flux (32, 32) 26.0 / G_IVAR ivar (32, 32) None / G_DQ mask (32, 32) None

dataset = FitsImageDataset.from_bands("cutout_*.fits", labels=labels)
dataset.band_zeropoints()  # {'G': 26.0, 'R': 26.0, 'Z': 26.0}
```

A `*_DQ` companion is a FITS **bitfield**, not a validity mask, so `from_bands`
decodes it through `mask_from_dq` (name the fatal bits with `bad_bits=`). Every
payload then carries `mask` as a boolean tensor where `True` means valid.

### 2. Preprocess with masks and IVAR intact

```python
from torchfits.transforms import Compose, MeshBackgroundSubtract, SigmaNormalize

pipeline = Compose(
    [
        MeshBackgroundSubtract(mesh=(4, 4), weighted=True),  # tiled sky (SExtractor)
        SigmaNormalize(stat="mad"),  # unit sky noise, zero-preserving
    ]
)

payload, label = dataset[0]  # {'flux', 'ivar', 'mask'}
processed = pipeline(payload)
```

`SigmaNormalize` divides by the robust per-channel dispersion *without*
subtracting an offset, so band ratios survive; the companion `mask` and `ivar`
travel with the flux through every transform, and `ArcsinhStretch(...,
propagate_ivar=True)` keeps `ivar` consistent by the delta method.

### 3. Already-normalized data is not normalized twice

Survey spectra frequently arrive continuum-normalized. Declare that and the
normalizers refuse to redo the reduction instead of discarding the common flux
scale:

```python
from torchfits.transforms import DataState, DataStateError, Payload, SigmaNormalize

try:
    SigmaNormalize()(Payload(flux=flux, state=DataState.CONTINUUM_NORMALIZED))
except DataStateError as exc:
    print(exc)
    # SigmaNormalize expects state [normalized, physical, stored], but the
    # payload declares 'continuum_normalized'. ...
```

The same contract stops `FITSHeaderScale` from applying BSCALE/BZERO a second
time to data the reader already calibrated, and the state follows the payload
through a `Compose` pipeline.

### 4. Spectra, IFU cubes and catalogs share the loader contract

```python
from torchfits.data import (
    FitsCubeDataset,
    FitsSpectrumDataset,
    FitsTableIterableDataset,
    make_loader,
)

spectra = FitsSpectrumDataset(
    "spec_*.fits",
    hdu=1,
    column="FLUX",
    ivar_column="IVAR",
    mask_column="DQ",
    mask_is_dq=True,
    wavelength_column="WAVE",
    labels=labels,
)
# {'flux', 'ivar', 'mask', 'wavelength'} — parallel arrays, no resampling needed

cube = FitsCubeDataset("ifu_cube.fits", spectral_slice=(8, 16))  # spectral window

# Contiguous row ranges: every row is seen exactly once per epoch.
for chunk in FitsTableIterableDataset(
    "catalog.fits", hdu=1, batch_size=16, rank=rank, world_size=world, as_batches=True
):
    ...

loader = make_loader(spectra, batch_size=4)
```

### 5. The mask reaches the loss

```python
from torchfits.transforms import apply_mask

# Flagged pixels are filled, not fed to the model as real zero-flux data; the
# heavy-tailed range is clamped so a bright source cannot dominate layer one.
x = apply_mask(payload["flux"], payload["mask"], fill=0.0).clamp(-5.0, 25.0)
```

---

## DataLoader Best Practices: `make_loader` vs `DataLoader`

`torchfits.data.make_loader` is a tuned factory that wraps PyTorch's native `DataLoader` with astronomical defaults:

```python
from torchfits.data import FitsImageDataset, make_loader

dataset = FitsImageDataset("data/survey/*.fits", hdu=0)

# Tuned high-throughput loader
loader = make_loader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,
    persistent_workers=True,  # keep workers (and their warm read plans) across epochs
    seed=0,  # reproducible shuffle and worker seeds
    device="cuda",  # pinned host batches, copied one step ahead on a side stream
)
```

| Feature | Standard `torch.utils.data.DataLoader` | `torchfits.data.make_loader` |
|---|---|---|
| **Multi-worker FITS Collation** | Requires custom `collate_fn` | Built-in `fits_collate_fn` handles tensors, payload dicts and `Payload` |
| **Variable-shape spectra / cutouts** | Custom padding `collate_fn` | `pad=True` (validity mask) or `bucket_by=` |
| **Collation and shuffle defaults** | Manual implementation | Supplied by `make_loader` |
| **Remote HTTP URL Handling** | Dataset-specific | Dataset-specific caching and range reads |
| **Memory Pinning** | `pin_memory=False` by default | Pinned automatically with `device="cuda"` |
| **Host-to-device overlap** | Manual CUDA stream code | `device=` (copy stream + events), `device_transform=` on the copy |

---

## Is the GPU Waiting for Data? {#gpu-never-idle}

[`bench_training_loop.py`](published-examples/bench_training_loop.py) times a
training step fed by a *perfect* loader (the same batches pre-placed in device
memory) against the same step fed by `make_loader(..., device=...)` from a warm
local cache, for four reference workloads: ResNet-18 on 3-band cutouts, a U-Net
on tiles cut from multi-extension CCD frames, a 1-D CNN on spectra with
inverse variance and masks, and an MLP on catalog rows selected with `where=`.
A ratio of 1.00 means the loader never makes the model wait.

```bash
python examples/bench_training_loop.py                        # CPU-sized run
python examples/bench_training_loop.py --device cuda --num-workers 8 --json gpu.json
python examples/bench_training_loop.py --workload spectra --profile
```

`--profile` adds a single-process breakdown of one loader batch (file reads,
collation, host-to-device copy, device transform), which tells you how many
workers a workload needs: one worker delivers a batch every
`read + collate` milliseconds, so the step time divided by that is the
minimum `num_workers`. On a CPU the model and the workers share the same
cores, so the ratio there mostly measures that contention; the GPU runs are
the ones that matter.

Two habits keep the ratio at 1: apply normalisation as a batched
`device_transform=` on the GPU rather than a per-sample `transform=`, and give
an in-memory catalog (`FitsTableDataset`) `num_workers=0`, since its batches
are gathered per column in about 0.1 ms and a worker process only adds a
transfer.

## Survey recipes {#survey-recipes}

One recipe per archive: the `Band` spec that assembles its science,
uncertainty and quality planes with
[`FitsMultiBandDataset`](api-data.md#fitsmultibanddataset) (or
`FitsSpectrumDataset` for spectra), and a batched
[augmentation](api-transforms.md#augmentation) pipeline applied to each batch
after loading. [`example_ml_survey_recipes.py`](published-examples/example_ml_survey_recipes.py)
runs all of them on small synthetic files laid out like each archive's
products (no network), checks the payloads and prints the loader throughput.

```python
from torchfits.data import Band, Ext
from torchfits.transforms import Compose, RandomDihedral, RobustNormalize

# HST _flt.fits: SCI/ERR/DQ per chip, chips told apart by EXTVER.
# DQ 4 = bad detector pixel, 16 = hot, 256 = saturated: bits 2, 4, 8.
hst = [
    Band("F814W", sci=("SCI", v), sigma=("ERR", v), dq=("DQ", v), bad_bits=[2, 4, 8])
    for v in (1, 2)  # one dataset per chip, then ConcatDataset
]

# JWST _cal.fits, one file per filter: SCI/ERR/DQ, DQ bit 0 is DO_NOT_USE.
jwst = [
    Band(f, sci="SCI", sigma="ERR", dq="DQ", file=f, bad_bits=[0])
    for f in ("F115W", "F200W", "F444W")
]

# Euclid MER: BGSUB mosaic, RMS and FLAG maps are separate files per band.
euclid = [
    Band(
        b,
        sci=Ext(0, file=f"{b}-BGSUB-MOSAIC"),
        sigma=Ext(0, file=f"{b}-MOSAIC-RMS"),
        dq=Ext(0, file=f"{b}-MOSAIC-FLAG"),
    )
    for b in ("VIS", "NIR_Y", "NIR_J", "NIR_H")
]

# Rubin visit image: IMAGE / MASK / VARIANCE; mask planes are named in the
# MASK header's MP_* keys (MP_BAD = 0, MP_SAT = 1, MP_CR = 3, MP_NO_DATA = 8).
rubin = [Band("i", sci="IMAGE", variance="VARIANCE", dq="MASK", bad_bits=[0, 1, 3, 8])]

# Legacy Survey bricks: tile-compressed image-<band> / invvar-<band> files.
legacy = [
    Band(b, sci=Ext(1, file=f"image-{b}"), ivar=Ext(1, file=f"invvar-{b}"))
    for b in "grz"
]

augment = Compose([RandomDihedral(), RobustNormalize()])  # batched, after loading
```

A sample is a path for one multi-extension file (HST, JWST with one filter,
Rubin) or a `{key: path}` mapping when the planes are spread over files (the
`file=` keys above). Spectra use `FitsSpectrumDataset`:

```python
from torchfits.data import FitsSpectrumDataset

# SDSS spec-PLATE-MJD-FIBER.fits: COADD table; and_mask is a bitfield.
sdss = FitsSpectrumDataset(
    "spectra/spec-*.fits",
    hdu=1,
    column="flux",
    ivar_column="ivar",
    mask_column="and_mask",
    wavelength_column="loglam",
    mask_is_dq=True,
)  # make_loader(sdss, pad=True): spectra differ in length

# DESI coadd: B/R/Z _FLUX/_IVAR/_MASK rows per target, one shared _WAVELENGTH.
desi_target_7 = FitsSpectrumDataset(
    ["coadd-main-dark-10032.fits"],
    hdu=["B_FLUX", "R_FLUX", "Z_FLUX"],
    ivar_hdu=["B_IVAR", "R_IVAR", "Z_IVAR"],
    mask_hdu=["B_MASK", "R_MASK", "Z_MASK"],
    wavelength_hdu=["B_WAVELENGTH", "R_WAVELENGTH", "Z_WAVELENGTH"],
    mask_is_dq=True,
    row=7,
    layout="concat",
)  # one per target row, combined with ConcatDataset
```

Loader throughput the script measured for its 32 synthetic samples (64 × 64
cutouts; one process, `num_workers=0`, warm page cache, the augmentation
pipeline included; a shared 4-core CPU, so treat it as an order of magnitude
and run the script on your machine):

| Recipe | Files per sample | Planes per sample | Samples/s |
|---|---:|---:|---:|
| HST `_flt` (one chip) | 1 | 3 | ~1,800 |
| JWST `_cal`, 3 filters | 3 | 9 | ~600 |
| Euclid MER, 4 bands | 12 | 12 | ~600 |
| Rubin visit image, rebinned 2 × 2 | 1 | 3 | ~1,500 |
| Legacy Survey, `grz`, tile-compressed | 6 | 6 | ~500 |
| SDSS `spec` (≈ 4,000 pixels) | 1 | 4 columns | ~1,300 |
| DESI coadd, B+R+Z (≈ 8,000 pixels) | 1 | 12 | ~750 |

Per-sample cost grows with the number of files opened: spread a sample over
fewer files (or stage a [decoded cache](api-remote.md#decoded-cache-layouts))
and use DataLoader workers when a sample needs many.

## Related Example Scripts

| Script | Topic |
|---|---|
| [`example_ml_galaxyzoo_legacy.py`](published-examples/example_ml_galaxyzoo_legacy.py) | End-to-end Galaxy Zoo 1 CNN morphology classification |
| [`example_ml_training_loop.py`](published-examples/example_ml_training_loop.py) | Raw FITS to a training step: band discovery, DQ masks, the data-state contract, and spectra/IFU/catalog loaders |
| [`example_megacam_cr_denoise.py`](published-examples/example_megacam_cr_denoise.py) | FITS-native Noise2Noise calibration, held-out dark test, and conservative science CR repair |
| [`example_megapipe_cutout_collage.py`](published-examples/example_megapipe_cutout_collage.py) | High-throughput survey mosaic cutouts and Lupton RGB collage |
| [`example_image_dataset.py`](published-examples/example_image_dataset.py) | Minimal `FitsImageDataset` + `make_loader` pipeline |
| [`example_data_catalogs.py`](published-examples/example_data_catalogs.py) | Tabular catalog and cutout dataset integration |
| [`example_custom_transform.py`](published-examples/example_custom_transform.py) | Custom `FITSTransform` data augmentations |
| [`example_make_loader_vs_dataloader.py`](published-examples/example_make_loader_vs_dataloader.py) | Performance benchmark comparing `make_loader` vs `DataLoader` |
| [`example_ml_survey_recipes.py`](published-examples/example_ml_survey_recipes.py) | Per-survey recipes (HST, JWST, Euclid, Rubin, Legacy Survey, SDSS, DESI) on synthetic files with each archive's HDU layout, with measured loader throughput |
| [`bench_training_loop.py`](published-examples/bench_training_loop.py) | "GPU never idle": training step with `make_loader(device=...)` vs a perfect in-memory loader on four reference workloads |
