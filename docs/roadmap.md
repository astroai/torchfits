# Roadmap

torchfits reads and writes FITS as tensors and tables. World coordinates, units, and source finding stay in other packages.

## Where things stand

**1.3.3** (2026-11-20) dropped the per-PyTorch-minor release lanes. The native
extension no longer links libtorch: decoded buffers reach PyTorch through
DLPack. It targets the CPython stable ABI, so one wheel per platform works with
PyTorch 2.12 and every later release.

Earlier in the **1.3 release series**, torchfits moved
to Python 3.11–3.15 (3.10 is dropped), made `torchfits.open()` and header/HDU
inspection run without importing PyTorch, and wrapped native table buffers in
Arrow instead of staging them through a copy. The [changelog](changelog.md) has
the notes. The changes that matter for what you call:

- Header and metadata reads go through `libtorchfits_core` and do not load PyTorch.
- Arrow reads (`table.read`) do not import PyTorch either: fixed columns, numeric
  vectors, and fixed-width byte strings are zero-copy views over the decoded
  column storage. Tensor reads stay on `read_torch`.
- Transforms can carry inverse-variance and masks, and they refuse to calibrate data that is already calibrated.
- Scaled BITPIX=32 and 64 images are read as float64. Scaled BITPIX=8 and 16, including `quantize="robust"`, are float32.
- The legacy `torchfits.cpp` module is removed; the native surface is internal (`torchfits._cpp`).

**1.1** added checksummed writes, streaming `where=` filters, and the remote downloader. **1.0** (2026-08-09) was memory-mapped image reads, table filters, the datasets, and the CLI.

**1.4.0** (release candidate) aims to be the FITS release to beat: faster
than every earlier torchfits release and every other FITS library on each
benchmark case, and complete on the FITS 4.0 format. The
[changelog](changelog.md) lists every change; the main lines are:

- **ML pre-processing**: batched transforms that run on the GPU without host
  round trips, fast robust statistics on the device, astronomy-aware
  augmentation (flips, crops, flux-conserving rebinning, noise from inverse
  variance), multi-band samples assembled by `EXTNAME`, and loaders that
  prefetch into device memory.
- **Remote and cached fetching**: `s3://`, `gs://`, `az://`, VOSpace, HTTP and
  shared filesystems, partial byte-range reads of headers, rows, tiles and
  columns, `torchfits.stage()` onto node-local storage (`$SLURM_TMPDIR`,
  CANFAR `/scratch`), a managed cache with a size budget, a decoded
  device-ready layout, and cache statistics.
- **Native throughput**: parallel tile decompression and compression, 64-bit
  heap descriptors, faster variable-length columns, native `where=` for
  `read_torch`, and command-line tools that start without PyTorch.
- **Out of core**: streaming image and table writers, in-place image section
  updates and one-call header edits (`update_header`).
- **FITS 4.0 coverage**: tiled table compression, random groups (read and
  write), `A3DTABLE`, `INHERIT`, shaped string arrays, nested columns with
  nulls, time columns as timestamps, and grouping tables.
- **Usability, CLI and docs**: errors that name the file, HDU, column or
  keyword; CLI equivalents of common fpack, imcopy, fitscopy, fitsverify,
  fitsdiff, ftools and STILTS tasks; migration guides; a performance guide and
  a cookbook.

## Next

Later **1.4.x** releases carry only bug fixes (each with a regression test)
and newer bundled CFITSIO. There is no 1.5: everything incremental lands in
1.4.0, and the next series, **2.0**, is only about reading FITS data straight
from storage into GPU memory.

Every step is measured in
[torchfits-harness](https://github.com/astroai/torchfits-harness) against
earlier releases and the other FITS libraries.

Out of scope: world coordinates, units, catalog cross-matching and source
finding stay in other packages, and so do spectroscopy and continuum
transforms.

2.0 moves bytes from storage into GPU memory without a host copy and decodes compressed tiles on the GPU with its own codecs. The 1.x read and write calls stay as they are.
