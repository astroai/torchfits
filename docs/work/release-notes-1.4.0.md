### Changes from 1.3.3

1.4 completes the FITS features planned for the 1.x series. The 1.4.x series
will receive bug fixes and bundled CFITSIO updates. Larger changes are planned
for 2.0.

### Added

- Tile-compressed binary tables, including reads of selected columns and row
  tiles, streaming writes, and CLI compression and expansion.
- Streaming image writers, writes into image subsets, in-place header updates,
  random-groups support, grouping-table members, and VOTable output.
- `torchfits.stage()` for local files and remote sources, cache budgets,
  resumable transfers, offline reads, and optional decoded FITS or array caches.
  Object stores use the optional `torchfits[cloud]` extra.
- HTTP range reads for images, cutouts, headers, and tables, so small reads can
  fetch the required parts of a large remote file.
- Dataset row windows, lazy table reads, multiband decoded caches, and batch-aware
  transforms for masks, inverse variance, background subtraction, and RGB images.
- CLI header templates, FITS conformance checks, compression trials, in-place
  compression, and progress reporting.

### Fixed

- NaN preservation in quantized floating-point images, signed and unsigned
  scaling, nested table nulls, variable-length arrays, and string decoding.
- Stale readers after file replacement, concurrent readers and writers,
  descriptor exhaustion, and failed or interrupted output publication.
- Bounds checks and thread-safety fixes in bundled CFITSIO for compressed
  images, compressed tables, and malformed files.

### Performance and wheels

- Parallel image tile encoding and decoding, faster table projections and
  filters, and lazy CLI imports. Measurements and their host details live in
  [torchfits-harness](https://github.com/astroai/torchfits-harness).
- The native extension exchanges buffers through DLPack and targets the CPython
  stable ABI. Python 3.12 and later share one wheel per platform, and Python 3.11
  has its own wheel. Linux x86_64 and aarch64 and macOS 14+ arm64 are supported.
- Bundled CFITSIO remains 4.7.0 with local fixes. PyTorch 2.12+ is supported,
  with PyTorch 2.15+ required on macOS with Python 3.15.

### Upgrading from 1.3

- Python 3.11+, NumPy 2.4.6+, and PyArrow 26+ are required.
- String decoding is strict by default. Use `encoding=` for the source encoding
  or `decode_errors="replace"` when replacement is acceptable.
- Recreate quantized image files written by 1.3 from input images containing
  NaNs. Those pixels could have been stored incorrectly.
- New exception classes retain the built-in base classes callers already catch.
  Code matching error-message text may need adjustment.
- `shape_cells=False` and SQL three-valued null filtering remain the defaults
  through 1.x. Reads, writes, and device transfers keep their established
  defaults.

The [upgrade guide](compatibility.md#upgrading-from-13) describes the behavior
changes. The [format coverage table](compatibility.md#fits-format-coverage)
lists the tests for each supported FITS feature.
