# Environment & Platform Compatibility

Supported Python versions, PyTorch versions, CUDA flavors, and operating systems for **torchfits**.

For supported FITS formats, HDU types, tile compression, and catalog features, see [Evaluation](evaluation.md).

---

## Supported Environments

| Component | Prebuilt Wheels | Source Builds |
|---|---|---|
| **Python** | **3.11** (`cp311` wheel), **3.12–3.15** (one `cp312-abi3` wheel) | **3.11+** |
| **PyTorch** | **2.12 or newer** (`torch>=2.12`, no upper bound) | Same; the build needs no PyTorch |
| **Hardware & CUDA** | **CPU**, **any CUDA build of a supported PyTorch**, **Apple Silicon MPS** | All PyTorch-supported compute devices |
| **Operating Systems** | **Linux** (`x86_64` with SSSE3, `aarch64`, glibc 2.28+)<br>**macOS 14+** (`arm64` Apple Silicon) | Linux with glibc 2.28+, macOS 14+; `x86_64` builds require an SSSE3 CPU |
| **Core Libraries** | **NumPy ≥ 2.4.6**, **PyArrow ≥ 26.0.0** | Same |

---

## PyTorch Version Support

The native extension includes and links no libtorch. It decodes FITS data into
its own buffers and hands them to PyTorch through DLPack (zero copy), using
only PyTorch's public Python API. A wheel is therefore not tied to the PyTorch
C++ ABI of any one minor release, and the same wheel works with every PyTorch
from the floor up.

| PyTorch Version | Status |
|---|---|
| **2.12 – 2.15** | Tested in CI (floor and newest), `pip install torchfits` |
| **Newer releases** | Supported (no upper bound); report regressions |
| **Older than 2.12** | Unsupported (below the tested floor) |

The floor and the newest tested minor live in `scripts/torch_support.json`.

---

## CUDA & Accelerator Compatibility

- **Universal CUDA / CPU Wheels:** A single `torchfits` wheel functions with every CUDA flavor of every supported PyTorch (`cu126`, `cu128`, `cu130`, ...) as well as CPU-only (`+cpu`) installations. Decoding runs on the CPU; `device=` moves the result with PyTorch.
- **Apple Silicon (MPS):** Native `arm64` wheels for macOS leverage Metal Performance Shaders (`device="mps"`).
- **Graceful Fallback:** CUDA-built environments run seamlessly on CPU-only machines via automatic CPU fallback.
- **MPS dtype handling:** `device="mps"` (and `mps:N`) downcasts `float64 → float32` and `complex128 → complex64` before the host-to-device transfer because MPS has no native 64-bit float/complex. Each downcast emits a `UserWarning` (Python's default filter shows it once per call site): `MPS does not support float64; downcasting to float32 (precision loss)` and `MPS does not support complex128; downcasting to complex64 (precision loss)`. The result keeps its shape and lands on the requested device; CPU and CUDA paths keep 64-bit.
- **Scaled images:** A real `BSCALE`/`BZERO` on BITPIX=8 or 16 is read as float32. The same on BITPIX=32 or 64 is read as float64, so integers above 2^24 are not rounded. `BLANK` on a plain integer image uses that same float dtype so the blank pixel can be NaN. Signed-byte and unsigned integer conventions (`BZERO` of -128, 32768, or 2147483648 with `BSCALE=1`) stay integers. Native `BITPIX=-32` images stay float32. Table `TSCAL`/`TZERO` on real columns is float64.

### Known limitations

- **Python 3.15 on macOS needs PyTorch 2.15+:** PyTorch 2.14's cp315 macOS and Windows wheels were built against CPython 3.15.0b3 headers, whose `PyThreadState` layout predates 3.15.0b4. The first Python-level tensor operation outside the main thread then segfaults inside pybind11's `gil_scoped_acquire` ([pytorch/pytorch#200779](https://github.com/pytorch/pytorch/issues/200779)); the Linux cp315 wheels are unaffected. The torchfits `cp312-abi3` wheel installs on macOS Python 3.15; pair it with PyTorch 2.15 or newer, which is the pairing CI and the release wheel tests run on macOS Python 3.15.
- **No Windows support:** Prebuilt wheels and the required CI lanes are Linux and macOS only; Windows is documented as unsupported (a manual Windows lane builds the port in progress).
- **Runtime env knobs:** every `TORCHFITS_*` variable the library reads, with its default and effect, is listed under [Environment variables](architecture.md#environment-variables). Those knobs are not a stable public API and may change without notice.
- **`KMP_DUPLICATE_LIB_OK`:** importing `torchfits` runs `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` before PyTorch loads. macOS otherwise aborts when PyTorch's `libomp` and a second OpenMP runtime (Homebrew or conda) are both mapped. An existing value is left alone. See [Install](install.md) if you import `torch` first.
- **CFITSIO DNS:** `http`/`https`/`ftp`/`ftps` paths (and CFITSIO's `httpmem://`, `httpfile://`, `root://`, `gsiftp://` and similar driver variants) are classified at guard time: any address that is not globally routable (private, loopback, link-local, shared `100.64.0.0/10`, reserved) is blocked, and a numeric host must be canonical dotted-decimal IPv4 (`0177.0.0.1`, `127.1` or `2130706433` are refused because resolvers disagree on them). Python fetches (`http_open`) dial the addresses from that lookup, or, when `http_proxy`/`https_proxy` applies, connect to the proxy, which resolves the (still guarded) target itself. A URL that CFITSIO opens itself is only checked then; the driver re-resolves the host afterwards (residual TOCTOU, DNS rebinding). CFITSIO follows an `http` 301/302 redirect only when it stays on the same host; a redirect to another host fails the open instead of reaching an unchecked target (libcurl `https` opens never follow redirects). Pinning those connections would need a custom CFITSIO driver and is not implemented.
- **Removed knobs (1.3.0):** `handle_cache_capacity` on a table read, `handles=` on `clear_file_cache()`, `torchfits.cache.configure_cache()`, `CacheManager.configure_cpp_cache()`, and `TableHDU(col_stats=...)` are gone. `cache_capacity` still controls the read cache and `fast_header` still affects the unified-reader fallback.

---

## Upgrading from 1.3

The next release after 1.3.3 (on `main` until it is tagged) changes a few
results that 1.3 returned silently. Most code needs no change; check the items
below if you read non-ASCII tables, catch column errors by type, or script the
CLI.

**Breaking: string columns decode strictly.** 1.3 decoded character (`A`)
columns with `errors="ignore"`, so bytes the encoding could not decode
vanished (`b'caf\xe9'` read as `'caf'`, and `where="NAME == 'caf'"` matched
it). Every read path -- `table.read` / `scan` / `reader` / `schema`, `where=`
string comparisons, `TableHDU.get_string_column` and the converters that read
a path -- now raises `UnicodeDecodeError` naming the column. Pass the encoding
the file really uses (`encoding="latin-1"`), or `decode_errors="ignore"` for
the 1.3 result (`"replace"` keeps a U+FFFD per bad byte); see
[`table.read()`](api-tables.md#tableread). Tensor reads (`read_torch`,
`scan_torch`, the table datasets) return raw `uint8` bytes and are unaffected,
except for a `where=` predicate that compares a string column.

**Tables**

- A tile-compressed table (`ZTABLE`, written by `fpack -table`) reads as the
  table it stores on every path; 1.3 returned its raw tile columns (one row
  per tile, byte-array cells). Table mutations refuse such a table, and
  `table.write` / `table.writer` / `torchfits compress --table` write one; see
  [Tile-compressed tables](api-tables.md#tile-compressed-tables). Two
  interoperability limits: `funpack` crashes on a compressed table with a
  `PA` (string array) column, even its own `fpack` output, and compressing a
  table drops its `THEAP` card, so a `CHECKSUM` it carried no longer verifies
  after decompression (refresh it with `torchfits.write_checksums()`).
- A column whose `TTYPE` repeats an earlier column's name is named `COL<n>` on
  every path (1.3 dropped it from `read`/`scan` results while `schema()`
  listed it); see [Column names](api-tables.md#column-names).
- An unknown column name raises `torchfits.UnknownColumnError` and a new name
  that is already in use raises `torchfits.ColumnExistsError`. Both subclass
  `KeyError` and `ValueError`, so existing `except` clauses still catch them.
- `TableHDU.num_rows` / `TableHDURef.num_rows` raise on a malformed `NAXIS2`
  or an unreadable header instead of reporting 0 rows.
- `append_rows` / `insert_rows` fill an omitted float or complex column with
  NaN (was 0) and store an omitted integer column's `TNULL` unscaled, so it
  reads back as null.
- A string clipped to its column width by `table.write(schema=...)`,
  `insert_column` / `replace_column` or a streamed batch now emits a
  `RuntimeWarning`, as the row mutations already did.
- A column with an explicit repeat of 1 (`TFORM = '1E'`) reads as a scalar
  Arrow array, as `schema()` describes it, instead of `FixedSizeList[1]`.
- `table.write` / `table.writer` with `table_type="ascii"` raise
  `ValueError` for NaN or infinite values (1.3 wrote a file no reader could
  parse back), for vector or N-D cells (1.3 wrote their elements as extra
  rows) and for a `tdim` in `schema=`; a `TDIMn` card in `header=` is
  dropped with a `UserWarning`. Use a binary table for such data.
- Variable-length columns past a 2 GiB heap are written with 64-bit `Q`
  descriptors (1.3 stopped with a CFITSIO overflow error), and a `P` table
  that grows past it through `append_rows` / `insert_rows` / `update_rows` or
  a streamed batch is widened to `Q` (the row edits on a copy published
  atomically, the stream in its temp file); every FITS 4.0 reader
  (astropy, fitsio, CFITSIO) reads `Q`. A `TFORMn` card in `header=` that
  would change a column's layout is no longer written over it.
- Streamed table writes (`table.writer`, `table.write` of batches) give an
  integer column with nulls in its first batch an automatic `TNULL` (1.3
  raised `ValueError` without `schema=`), accept `quantize=` (1.3 raised
  `ValueError`) and can append the table as a new HDU of an existing file
  with `append=True`.
- `read_torch` row tensors of a variable-length column are views of one
  buffer per column (1.3 gave each row its own), so a kept row keeps the
  whole column's values alive; `.clone()` it to keep only the row.

**Images and compression**

- NaN pixels of a float image written with a quantizing codec (`RICE_1`,
  `GZIP_2`, `HCOMPRESS_1`, `BZIP2_1`, or any `quantize_level`) are kept as
  NaN. 1.3 stored them as arbitrary integers that every reader decoded as
  garbage, so rewrite such files from their source data. NaN-free and
  lossless (`GZIP_1`) images are written exactly as before.
- A `BZERO` / `BSCALE` in `header=` no longer applies to an `int8` image
  (1.3 replayed `BZERO = 0` over the signed-byte `BZERO = -128`, shifting
  every value by 128), as it already did not for unsigned images. `BLANK` in
  `header=` is dropped from a float image, with a `UserWarning` (FITS allows
  it only on integer images; fitsverify rejected the file).
- `compress="PLIO_1"` on a floating-point image raises `ValueError` (still a
  `RuntimeError`, so `except RuntimeError` keeps catching it) before anything
  is written; `write()` no longer wraps it in "Failed to write FITS file".

**Remote files**

- `read()`, `read_tensor()`, `read_hdus()`, the header readers
  (`read_header`, `read_shape`, ...) and the table readers fetch an
  `http(s)://` URL by HTTP Range requests in Python instead of handing it to
  CFITSIO's network driver, and fetch only the bytes the call needs (see
  [Remote files](api-core-io.md#remote-files)); results are unchanged. A
  failure names the URL and the HTTP status (`OSError`) rather than
  CFITSIO's error stack, and a redirect is followed the way remote downloads
  follow it: every hop re-checked by the SSRF guard, credentials dropped when
  it leaves the origin (CFITSIO refuses cross-host redirects). Set
  `TORCHFITS_HTTP_PARTIAL=0` for the 1.3 behaviour. A list of URLs given
  to `read()` or `read_batch()` is read the same way, URL by URL.
  `torchfits.open()` on an `http(s)://` URL is unchanged (CFITSIO downloads
  the file); on an object-store or VOSpace URL it opens the whole-file cache
  entry (1.3 raised "file not found").
- `open_subset_reader()` on a URL reports the HDU index it resolved in
  `.hdu` (1.3 returned `-1` for an EXTNAME), and refuses a table HDU with
  `ValueError` as before.

**Datasets and transforms**

- `FitsTableDataset` rows of a variable-length column are 1-D tensors, as
  `FitsTableIterableDataset` yields them (1.3 returned Python lists). Only the
  native reader's own I/O errors fall back to pyarrow now, logged at
  `WARNING`; any other error is raised.
- `FitsStagedCutoutIterableDataset` raises `ValueError` when a file's flux
  bands or `ivar_hdu` / `mask_hdu` companions differ in shape (1.3 cut them at
  the same window anyway).
- A normalizer's `forward()` on a typed `Payload` records its inverse
  statistics in `meta["torchfits.inverse_stats"]`; see
  [Transforms](api-transforms.md).
- `read_batch(strict=True)` raises the failing file's own error, the one a
  single `read()` of it raises.
- `fits_collate_fn` raises `ValueError` naming the field and the shapes for a
  ragged batch (1.3 let `torch.stack`'s `RuntimeError` through), collates
  `Payload` samples and payload dicts carrying `state` / `meta` (1.3 raised),
  and completes a `mask` missing from some samples as all-valid. See
  [`fits_collate_fn`](api-data.md#fits_collate_fn).
- Medians, MADs and percentiles of an image (band, or other group) larger
  than 131,072 pixels come from a fixed, seeded subsample of 131,072 pixels by
  default, in every robust transform, `estimate_background` and
  `zscale_limits`; `MeshBackgroundSubtract` reads 4,096 pixels per tile. The
  results are deterministic and within the tolerances in
  [Accuracy of the robust statistics](api-transforms.md#accuracy-of-the-robust-statistics);
  pass `exact=True` for 1.3's full-frame values. Smaller images are
  unchanged, and so is a large one whose sample holds fewer than 1,024
  valid pixels: it is summarised from its own valid pixels (exactly, when
  there are at most 131,072).
- `float16` / `bfloat16` input returns `float16` / `bfloat16` from every
  transform (1.3 returned `float32` from the normalizers, clips and mesh
  background), computed in `float32`; a `float16` result too large for
  `float16` saturates at ±65504. Cast the output if your model expects
  `float32`.
- `FITSHeaderScale` on a bare tensor treats `mask=` and non-finite values as
  no data (returns `NaN` there), as it always did for payloads.

**Remote files and the cache** (see [Remote sources and caching](api-remote.md))

- A fetch that fails transiently (dropped connection, timeout, HTTP 408, 429
  or 5xx) is retried 3 times with exponential backoff and jitter, honouring
  `Retry-After`, and resumes from the partial file; 1.3 failed at once. Set
  `TORCHFITS_FETCH_RETRIES=0` for the 1.3 behaviour. HTTP errors are raised as
  `FileNotFoundError` (404), `PermissionError` (401/403) or `OSError` naming
  the status, with credentials redacted from the URL (1.3 raised
  `urllib.error.HTTPError`, whose message carried the full URL).
- A fetched FITS file whose `DATASUM` does not match its data is not cached
  and raises `torchfits.cache.IntegrityError`; `TORCHFITS_CACHE_VERIFY=0`
  caches it as 1.3 did.
- A presigned or token-bearing URL is cached under the URL without its
  signature and token parameters, so a re-signed URL hits the cache; an entry
  1.3 cached under the full signed URL is fetched once more.
- Inside a Slurm job (`$SLURM_TMPDIR`), a PBS/LSF/SGE job with a per-job
  `$TMPDIR`, or a CANFAR session (`/scratch`), remote files are fetched into
  the shared cache as before and copied to that node-local directory, which
  is the path datasets read. `TORCHFITS_LOCAL_CACHE=off` keeps the single
  1.3 cache.
- Remote datasets prefetch the next 16 files in the background (1.3: 2), at
  most 32 transfers at a time per process; staged-cutout datasets keep 2.
- A downloaded file is no longer `fsync`ed before it enters the cache
  (promotion is still an atomic rename, so a killed process never leaves a
  partial entry); set `TORCHFITS_FSYNC=1` for 1.3's durability against a
  power loss.
- `torchfits.cache.clear_cache(disk=True)` also clears the node-local tier.
- `TORCHFITS_OFFLINE=1` makes every network fetch, `torchfits.read()` of an
  `http(s)`/`ftp` URL included, raise `torchfits.cache.OfflineError`.

**CLI** (see [CLI](cli.md))

- Every output (FITS, Parquet, CSV, TSV, Arrow, PNG, `copy`, `setkey -o`) is
  written to a temporary file and renamed into place: a failure leaves an
  existing OUTPUT untouched. An OUTPUT that is a hard link to an INPUT is
  refused (exit `2`); one that is a directory, FIFO, socket or device is
  refused (exit `3`) and left as it is.
- `convert --to fits` keeps the table HDU in its stored form (`TFORM`,
  `TSCAL`/`TZERO`, `TNULL`, `TDIM`, `TUNIT`, `EXTNAME` and other cards) and
  streams it; 1.3 renamed the HDU and dropped those cards.
- `arith` is exact for 64-bit integer images and for float operands on
  integer images, saturating instead of wrapping; a NaN result into an integer
  image is a usage error (exit `2`). `arith` and `cutout` drop the stale
  `DATAMIN` / `DATAMAX`; `arith` and `transform` drop `BUNIT` when the unit
  changes, and `arith` refuses to add or subtract images with different
  `BUNIT` (exit `2`).
- `verify` reports a truncated file as an I/O error (exit `3`), even when it
  carries no checksum keywords; gzip and bzip2 files are decompressed for this
  check and `http(s)://` URLs are downloaded once to a temporary file (1.3
  passed a truncated `.gz` file on the HDUs CFITSIO could still read).
  `verify --strict` adds fitsverify-style standard checks.
- `copy` refuses an INPUT with a CFITSIO `[...]` filter (exit `2`; 1.3 copied
  the whole file); `copy -e` extracts HDUs.
- `compress --out-dir` writes `NAME.fz` and `decompress --out-dir` drops a
  trailing `.fz` (fpack / funpack naming); 1.3 kept the input file name.
- `compress` keeps checksums (fpack style, with `ZHECKSUM`/`ZDATASUM`) and
  `decompress` restores them; 1.3 dropped them. `compress --table-rows`
  without `--table` / `--table-only` is a usage error (exit `2`).
- `compress` and `decompress` copy table HDUs byte for byte, as fpack and
  funpack do (`--table` / `--table-only` still compress them, and
  `decompress` still expands a tile-compressed one); 1.3 re-encoded them
  from what it read: a scaled integer column with `TNULL` became `1D`
  floating point, and a table with a bit (`X`) column made the command fail
  (exit `3`).
- `table` previews are strict JSON: complex values are `{"re", "im"}` objects
  and undecodable bytes become U+FFFD.

---

## FITS format coverage

FITS 4.0 structures and registered conventions, each with the tests that
exercise it. This table is generated from `scripts/format_coverage.py`, and
`tests/test_format_coverage.py` fails if a listed test disappears or the
table drifts from the script, so a row cannot claim support its tests do not
show. Tests marked `performance` (`test_scale_large.py`) run with
`pixi run test-scale`.

<!-- format-coverage:begin (generated by scripts/format_coverage.py; do not edit) -->
| Feature | Status | Notes | Tests |
|---|---|---|---|
| Images, every `BITPIX` (8, 16, 32, 64, -32, -64), 1-D to N-D | Supported | Read and written as tensors in `(NAXISn, ..., NAXIS1)` order | `test_dataview_dtype_parity.py::test_dataview_dtype_matches_read`<br>`test_image_writer.py::test_every_dtype_matches_write`<br>`test_core_library.py::test_shape_and_image_info_state_their_axis_order` |
| Scaled images (`BSCALE` / `BZERO`, `BLANK`) | Supported | Physical values by default, stored integers with `raw_scale=True`; writes go through the inverse scaling | `test_core_library.py::test_scaled_image_metadata_round_trips`<br>`test_write_subset.py::test_scaled_image_inverse_scaling_and_blank`<br>`test_write_header_conformance.py::test_blank_kept_on_integer_images` |
| Unsigned and signed-byte conventions (`uint16`/`uint32`/`uint64`, `int8`) | Supported | Images and table columns, including the `BZERO`/`TZERO` = 2^63 `uint64` convention | `test_uint64_convention.py::test_image_roundtrip`<br>`test_uint64_convention.py::test_table_roundtrip`<br>`test_table_signed_byte.py::test_int8_column_roundtrip`<br>`test_write_header_conformance.py::test_int8_header_bzero_does_not_override_signed_byte_convention` |
| Tile-compressed images (RICE, GZIP_1/2, HCOMPRESS, PLIO, BZIP2) | Supported | Read and written with fpack's controls (tile shape, quantization, dither, `-i2f`); tiles coded on all cores | `test_tile_parallel.py::test_parallel_read_matches_serial`<br>`test_tile_parallel.py::test_parallel_write_is_byte_identical`<br>`test_compress_fpack_controls.py::test_tile_shape_sets_ztile_and_round_trips`<br>`test_compress_fpack_controls.py::test_hcompress_tile_shape`<br>`test_write_plio_unsigned.py::test_uint16_plio_roundtrip` |
| Quantized float compression (`ZQUANTIZ`, `ZDITHER0`) | Supported | `SUBTRACTIVE_DITHER_1/2`, `NO_DITHER`, fixed seeds give byte-identical files; NaN pixels kept | `test_tile_parallel.py::test_parallel_write_quantization_controls`<br>`test_compress_fpack_controls.py::test_default_gzip_float_stays_lossless`<br>`test_compress_float_nan.py::test_nan_survives_quantized_compression` |
| Streaming image writer (out-of-core mosaics and cubes) | Supported | `torchfits.image.writer()`: sections in any order (uncompressed) or tile-row bands (compressed), checksums, atomic publish | `test_image_writer.py::test_row_bands_match_write_byte_for_byte`<br>`test_image_writer.py::test_boxes_in_any_order`<br>`test_image_writer.py::test_checksum_and_header_cards`<br>`test_image_writer.py::test_nothing_is_published_before_close` |
| In-place image section updates | Supported | `write_subset()` on uncompressed images: inverse scaling, checksum refresh, `atomic=True` for a published copy | `test_write_subset.py::test_box_update_matches_rewrite`<br>`test_write_subset.py::test_checksums_stay_valid_without_full_recompute`<br>`test_write_subset.py::test_atomic_copy_on_write` |
| Random groups (`GROUPS = T`, UVFITS) | Supported | `read(path, hdu=0)` returns `RandomGroups`; `open()`, `read_shape()`, `read_hdu_type()` and `torchfits info` describe it; `write()` writes a `RandomGroups` (or an opened UVFITS `HDUList`) that passes fitsverify. See [Random groups](api-core-io.md#random-groups) | `test_random_groups.py::test_read_returns_random_groups`<br>`test_random_groups.py::test_scaled_integer_groups_and_blank`<br>`test_random_groups.py::test_open_lists_a_groups_hdu`<br>`test_random_groups.py::test_write_round_trips_a_read_uvfits`<br>`test_random_groups.py::test_write_an_opened_uvfits_with_its_extensions` |
| Binary tables, every `TFORM` type (`L X B I J K A E D C M`) | Supported | Scalar, vector and N-D (`TDIMn`) cells; scaled columns (`TSCAL`/`TZERO`) and `TNULL` | `test_table_bit_read.py::test_bit_column_roundtrip`<br>`test_table_vla_heap_decode.py::test_logical_cells_and_theap_gap`<br>`test_fits_schema.py::test_complex_tform_schema_and_bignum_repeat`<br>`test_table_tdim_cells.py::test_write_nd_cells_emits_tform_and_tdim`<br>`test_identity_scaled_tnull.py::test_schema_matches_read_for_identity_scaled_tnull` |
| ASCII tables | Supported | Read on every path and written with `table_type="ascii"` (finite scalars only) | `test_cli_convert_fits.py::test_convert_fits_ascii_table`<br>`test_write_header_conformance.py::test_ascii_table_of_finite_scalars_still_writes`<br>`test_cfitsio_backports.py::test_ascii_string_column_ignores_narrower_tdisp` |
| `XTENSION = 'A3DTABLE'` / `'3DTABLE'` | Supported | Read as a binary table on every path | `test_a3dtable.py::test_type_and_metadata`<br>`test_a3dtable.py::test_table_reads_match_bintable` |
| Variable-length arrays (`P` and `Q` descriptors) | Supported | Read on every path; writers switch to 64-bit `Q` when a heap passes 2 GiB (or on request with `1QJ`) | `test_table_vla_q_descriptors.py::test_q_column_reads_on_every_path`<br>`test_table_vla_q_descriptors.py::test_write_keeps_schema_q_descriptor`<br>`test_table_vla_q_descriptors.py::test_append_and_insert_rows_on_q_column`<br>`test_scale_large.py::test_vla_heap_past_2_gib_writes_q_descriptors` |
| String arrays (`TFORM = 'nA'` with `TDIM`) | Supported | `shape_cells=True` reads nested lists of strings / `uint8` cells; written from `(N, ...)` string arrays; `TDIM` survives an Arrow round trip. See [N-D cells](api-tables.md#n-d-cells-tdim) | `test_table_tdim_cells.py::test_tnull_and_string_tdim_columns`<br>`test_table_tdim_cells.py::test_fits_arrow_fits_round_trip_keeps_tdim` |
| Nulls in vector / N-D cells | Supported | Written in the fixed `TFORM` as NaN (floats) or a `TNULL` sentinel (integers); nulls are per element | `test_table_nested_nulls.py::test_integer_vector_nulls_use_tnull`<br>`test_table_nested_nulls.py::test_float_vector_nulls_are_nan`<br>`test_table_nested_nulls.py::test_nd_cells_with_nulls_keep_tform_and_tdim` |
| Tile-compressed tables (`ZTABLE`, `fpack -table`) | Supported | Read on every table path (only the row tiles and columns a read needs), written by `table.write(compress=...)` and `table.writer()`; `torchfits compress --table` / `decompress` | `test_ztable.py::test_arrow_reads_match_uncompressed`<br>`test_ztable.py::test_tile_boundaries_and_partial_decode`<br>`test_ztable.py::test_decompress_is_byte_exact`<br>`test_ztable.py::test_streaming_writer_compresses` |
| Streaming table writes (append as HDU, `quantize=`, integer nulls) | Supported | `table.writer()` and `table.write()` of batches: `append=True`, quantization fixed by the first batch, automatic `TNULL` | `test_table_write_stream.py::test_append_adds_a_table_hdu_atomically`<br>`test_table_write_stream.py::test_quantized_stream_first_batch_matches_one_shot`<br>`test_table_write_stream.py::test_integer_nulls_get_an_automatic_tnull`<br>`test_table_write_stream.py::test_many_batches_bounded_memory` |
| `HIERARCH` keywords | Supported | Written for keywords longer than 8 characters or with spaces; read back under the bare name | `test_header_conventions.py::test_hierarch_and_long_strings_round_trip` |
| Long strings (`CONTINUE`, `LONGSTRN`) | Supported | Read and written; a write declares `LONGSTRN` | `test_header_conventions.py::test_hierarch_and_long_strings_round_trip`<br>`test_header_conventions.py::test_long_string_in_a_table_header` |
| `INHERIT` convention | Supported (opt-in) | `read_header(..., inherit=True)`, `open(..., inherit=True)`, `torchfits header --inherit`; off by default. See [`read_header()`](api-core-io.md#read_header) | `test_header_inherit.py::test_read_header_inherit_merges_primary`<br>`test_header_inherit.py::test_open_inherit`<br>`test_header_inherit.py::test_cli_header_inherit` |
| In-place header edits | Supported | `write_checksums()`, `update_header()` and `torchfits setkey` reuse header padding; a header that must grow is rewritten to a copy published atomically | `test_header_conventions.py::test_setkey_reuses_padding_in_place`<br>`test_header_conventions.py::test_setkey_republishes_when_the_header_must_grow`<br>`test_update_header.py::test_one_call_sets_a_keyword_in_place` |
| Checksums (`DATASUM`, `CHECKSUM`) | Supported | Written by `checksum=True` and `write_checksums()`, kept valid by edits, checked by `verify_checksums()` / `torchfits verify` | `test_checksum.py::test_file_checksum_roundtrip_and_corruption`<br>`test_checksum.py::test_write_checksum_kwarg_covers_every_path`<br>`test_cli_setkey_integrity.py::test_setkey_checksum_stamps_selected_hdus` |
| Standard conformance checks (fitsverify) | Supported | `torchfits verify --strict`: mandatory keywords and order, value types, fill bytes, table consistency; also inside `.gz` / `.bz2` and on URLs | `test_cli_verify_strict.py::test_each_standard_error_fails_strict`<br>`test_cli_verify_strict.py::test_valid_files_pass_strict`<br>`test_cli_verify_strict.py::test_strict_checks_run_inside_gzip` |
| Whole-file compression (`.gz`, `.bz2`) | Supported | Read on every path; `.gz` is also written, `.bz2` is read only | `test_gz_header_index.py::test_index_matches_per_call_cfitsio`<br>`test_bz2.py::test_bz2_read_tensor_matches_plain`<br>`test_bz2.py::test_write_rejects_bz2_output_name`<br>`test_table_write_stream.py::test_gzip_target_is_gzip` |
| Remote files (HTTP(S), `s3://`, `gs://`, `az://`) | Supported (read) | Byte-range reads of only the headers, rows, tiles or columns a call needs. See [Remote files](api-core-io.md#remote-files) | `test_remote_partial.py::test_headers_of_every_hdu_come_from_ranged_fetches`<br>`test_remote_partial.py::test_cutout_of_a_large_image_fetches_only_its_rows`<br>`test_remote_partial.py::test_compressed_cutout_fetches_only_the_tiles_it_needs` |
| Time columns (`TIMESYS`, `MJDREF`, `TIMEUNIT`) as timestamps | Supported (opt-in) | `time_columns=` on `table.read` / `scan` / `reader` / `schema` / `to_pandas` / `to_polars` and the root `to_arrow`: Arrow timestamps from the FITS 4.0 time keywords (metadata only, no WCS); UTC is `tz="UTC"` with leap seconds counted, other uniform scales are naive with the scale in the field metadata; `UT1` and `LOCAL` are refused. See [Time columns](api-tables.md#time-columns) | `test_table_time_columns.py::test_relative_tt_times_use_the_split_reference_and_timezero`<br>`test_table_time_columns.py::test_utc_offsets_count_leap_seconds`<br>`test_table_time_columns.py::test_matches_astropy_fits_time_reader` |
| Grouping tables (`GROUPING` convention) | Supported (read) | `table.group_members()` lists the members, each resolved to `(path, hdu)` by `EXTNAME`/`EXTVER` or `MEMBER_POSITION`; groups are not written or edited. See [Grouping tables](api-tables.md#grouping-tables) | `test_table_grouping.py::test_members_resolve_to_path_and_hdu`<br>`test_table_grouping.py::test_hdu_argument_and_not_a_grouping_table` |
| WCS, units, coordinate frames | Out of scope | torchfits reads and writes the header cards; evaluate them with astropy | -- |
<!-- format-coverage:end -->

---

## Scale limits

Supported platforms are 64-bit Linux and macOS: file offsets, row counts and
element counts are 64-bit throughout. These numbers come from
`pixi run test-scale` (`tests/test_scale_large.py`, sparse files) and probes
on a shared 4-core Linux host; treat them as orders of magnitude.

| Case | Tested | Measured |
|---|---|---|
| Image HDU larger than 4 GiB | 4.46 GB int16 primary + extension past the 4 GiB offset | extension read, cutout at the last pixel: < 1 ms; `write_checksums` 3.7 s, `verify_checksums` 1.9 s |
| Image with more than 2^31 pixels | 2.15 GB uint8, `mmap=True` and `False` | full read 1.6 s, peak RSS ≈ image size |
| Tile compression of a > 2 GiB image | `torchfits compress --algorithm RICE_1` / `decompress` | ~6 s each, peak RSS ≈ image size + 0.2 GB |
| Table with more than 2^31 rows | 2^31 + 1000 one-byte rows | `row_slice` / `rows=` / `start_row` at the end: < 0.2 s; `where=` over every row 4.7 s; `scan(where=)` 4.6 s at 0.3 GB RSS |
| Table larger than 4 GiB | 600 M rows × 12 bytes (7.2 GB) | last-row reads < 1 ms; full `scan` / `scan_torch` 3–4 s at 0.2–0.3 GB RSS |
| Streaming write across 2^31 rows | `table.writer()` in 16 Mi-row batches, then `append_rows`, checksums | peak RSS 0.3 GB |
| Variable-length heap past 2 GiB | 17 × 128 MiB `PJ` cells: `table.write`; `table.writer()` and `append_rows` crossing 2 GiB | written with `Q` descriptors; widening a 2 GiB `P` table to `Q` mid-stream or on append rewrites its heap once; reads of the last rows < 0.1 s |
| Streaming image write past 4 GiB | `image.writer()`: 33,000 × 32,768 `float32` (4.3 GB) in 512-row bands; the same mosaic with `compress="RICE_1"` | 7.7 s uncompressed, 18 s RICE_1; peak RSS 0.14 GB above the interpreter's (one 64 MB band in flight); a cutout at the last pixel 10 ms |
| Tile-compressed table past 2^31 rows | `table.writer(compress=True)`: 2^31 + 5 one-byte rows in 16 Mi-row batches | written in 18 s (9.4 MB `ZTABLE`) at 0.6 GB peak RSS; rows past 2^31 read in 0.25 s (only their tiles are decoded); `scan(where=)` over every tile 11 s |
| Remote cutout of a 4.46 GB image | 64 × 64 cutout at the far corner of an `int16` image over HTTP (loopback server) | 2 Range requests, 6 MB fetched: the header, then the 64 rows the cutout crosses as one range (the 95 kB skipped per row costs less than another request), not the file |
| Many HDUs | 10,000-extension file | `torchfits.open` 0.34 s; read of any HDU after the first visit ~0.04 ms; `torchfits info` 0.7 s, `verify` 1.1 s, `stats` 3.7 s; `insert_hdu` / `replace_hdu` / `delete_hdu` rewrite the file: ~0.8 s |
| Many files | 10,000 files under `ulimit -n 256` | `read`, `read_batch`, datasets and a 4-worker `DataLoader` keep a handful of descriptors open |
| Repeated calls | 10,000 reads / writes / `where=` / `scan` / streaming writes / compressed reads | no RSS or descriptor growth |

Memory follows the result, not the file, except where a whole object is
materialized:

- `table.scan()` / `scan_torch()` (with or without `where=`) and
  `table.writer()` hold one batch at a time; use them for tables larger
  than RAM.
- `image.writer()` holds the section being written (for a compressed
  image, the band of whole tile rows being encoded); use it for mosaics and
  cubes larger than RAM.
- A remote read keeps only the byte ranges it fetched, in the byte-range
  cache (`TORCHFITS_RANGE_CACHE_BYTES`, 256 MiB by default), never the
  whole file.
- `table.read(where=)` and `table.read_torch(where=)` keep the matching rows
  only. `read_torch` scans one row window (about 64 MB) at a time, natively
  where it can (only the matching rows are gathered), else reading and
  masking the window:
  `where=` over a 2.1 GB one-byte column peaks at 0.26 GB RSS, and a 10%
  match on a 1.2 GB table at 0.5 GB.
- `FitsTableDataset` loads the table at construction; `lazy=True` keeps
  `cache_blocks × block_rows` rows per process (per `DataLoader` worker). With
  4 workers over a 5 M-row table: ~100 MB PSS per worker eager (copy-on-write
  shares the table), ~80 MB lazy.
- `torchfits stats` peaks at about twice the image; `compress` /
  `decompress` hold the decoded image once.
- `mmap=True` reads count mapped file pages in RSS; the kernel reclaims them
  like page cache.

Open descriptors are bounded by `TORCHFITS_MAX_CACHED_FDS` (default 32 raw
descriptors, see [Environment variables](architecture.md#environment-variables))
plus up to 8 cached table readers per thread (two descriptors each).
`clear_all_caches()` closes all of them.

Threads: reads, cutouts, table reads, checksums, file opens and writes run
without the GIL. A write (`write`, `write(compress=...)`, `insert_hdu` /
`replace_hdu`, `table.write`, `append_rows` and the other table mutations,
`table.writer()`) converts its input with the GIL held and releases it for
CFITSIO's create, data write (including tile compression) and close; four
threads writing separate 64 MB images finish about 2× sooner than with the
GIL held, and compressed writes about 2.4×. Header cards are still written
with the GIL. Calls under ~100 µs (headers, tiny images) are bound by Python
overhead and do not speed up with more threads. Because the payload is
written without a copy, do not resize, `set_()` or otherwise mutate a tensor
from another thread while it is being written (the same contract as torch's
own operations): a resize frees the buffer being written and can crash the
process.

---

## Defaults

Every default below is chosen so that a call without options is correct
first and fast second; the reason is given with each. The environment
variables are listed with their effect under
[Environment variables](architecture.md#environment-variables).

### Reading

| Setting | Default | Why |
|---|---|---|
| `mmap=` on image reads | `"auto"` | Memory-maps small files (under 1 MiB), tile-compressed images and `BITPIX` 8 / 64 / -64 images; reads larger `BITPIX` 16 / 32 / -32 images with a direct `pread` into the output tensor. Those need a byte swap anyway, and copying them once into fresh memory avoids faulting in a mapping that the swap would touch a second time. `True` / `False` force one path; `TORCHFITS_COLD_NOMMAP=1` forces the direct read. |
| `mmap=` on table reads | `"auto"` (on) / `True` | Tables are read by column runs over the mapped file with a parallel byte swap; `mmap=False` reads the projection in parallel tiles instead (for filesystems where mapping is slow). |
| `decode_errors=` | `"strict"` | A byte the encoding cannot decode raises `UnicodeDecodeError` naming the column. 1.3 dropped such bytes silently, which changes string values without telling anyone; `"replace"` / `"ignore"` opt into a lossy decode. |
| `shape_cells=` | `False` | A `TDIMn` column reads as `(N, prod(cell))`, as in 1.3. **Decision: stays `False` through 1.x**; flipping it would change the shape of every N-D column existing code reads. Revisit for 2.0. |
| `apply_fits_nulls=` | `True` | `TNULL` cells read as nulls (Arrow) or NaN (scaled columns), never as the sentinel value; `where=` follows SQL three-valued logic. **Decision: `NOT (...)` keeps three-valued logic** (a null row is never selected by a negated predicate, so `NOT (A == 1)` and `A != 1` agree), as documented under [How null rows are filtered](api-tables.md#row-filters-where). |
| `cache_capacity=` (read cache) | `10` results | Repeated reads of the same small HDU are served from memory; entries are dropped when the file changes, and `0` turns the cache off. |
| `TORCHFITS_MAX_CACHED_FDS` | `32` descriptors | Raw descriptors kept open across reads. Unbounded retention starved every other library in the process (measured: 90 reads at `RLIMIT_NOFILE=64` held all 64 descriptors). Up to 8 table readers per thread are cached on top. |
| `TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES` | 64 MiB | Header offsets of visited HDUs (8 bytes each), so reaching HDU *n* of a 10,000-HDU file does not walk *n* - 1 headers again (~0.04 ms per read after the first visit). |
| `where=` window (`read_torch`) | ~64 MB of rows | Bounds peak memory of a filtered read to the matching rows plus one window (a 2.1 GB column peaks at 0.26 GB RSS). |

### Threads

| Setting | Default | Why |
|---|---|---|
| `TORCHFITS_NUM_THREADS` | hardware concurrency, capped at 64 | Sizes the one native pool for column decode, row filters, byte swaps and tile (de)compression; tile coding scales with cores (a 4096 x 4096 RICE `int16` read takes 38 ms on 4 cores, 115 ms when tiles were decoded serially). One process-wide pool, so `DataLoader` workers and CLI `-J` share it instead of multiplying threads. |
| CLI `-j` / `--jobs` | `0` = all cores | Intra-file threads for one file at a time. Output does not depend on it (byte-identical compressed files). |
| CLI `-J` / `--file-jobs` | `0` = all cores when 2+ files, else 1 | Files are independent; each worker caps PyTorch to one intra-op thread so the two knobs do not oversubscribe. |

### Datasets, loaders and remote files

| Setting | Default | Why |
|---|---|---|
| `make_loader(prefetch_factor=)` | `2` | PyTorch's own default: two batches per worker in flight. |
| `make_loader(prefetch_depth=)` | `1` | One batch copied to the device ahead of the one in use is enough to overlap the copy with a training step; more only holds more pinned memory. |
| `FitsTableDataset(lazy=True)` `block_rows=` / `cache_blocks=` | `256` / `64` | 16,384 rows cached per process (per worker): ~9 MB on a 2M-row, 8-column table, with sequential access near eager speed (~80-95k vs ~100k rows/s). Uniformly random access misses on most rows whatever the block size (~22k rows/s), so the small block keeps each miss cheap; raise `block_rows` for windowed shuffles (see [lazy tables](api-data.md)). |
| Remote dataset look-ahead | 16 files, 64 once files are small | Per-file latency dominates small files (staging 128 small files over a 20 ms link: 0.11-0.15 s); large files are bandwidth-bound and need fewer in flight. |
| `TORCHFITS_HTTP_RANGE_WORKERS` | `8` | Concurrent ranged GETs per partial read: enough to fill a high-latency link without opening more keep-alive connections per host than servers usually allow. |
| `TORCHFITS_RANGE_CACHE_BYTES` / `_TTL` | 256 MiB / 60 s | Partial-read bytes kept on disk, LRU-evicted; a cached file's version is trusted for a minute before one small request re-validates it. |
| `TORCHFITS_CACHE_MAX_BYTES` | unset (no limit) | The managed cache never evicts unless a budget is set: a silent eviction mid-job would refetch a training set. |
| `TORCHFITS_HTTP_TIMEOUT` / `TORCHFITS_FETCH_RETRIES` | 120 s / 3 | A stalled transfer fails instead of hanging a job; transient failures (dropped connection, 429, 5xx) retry with backoff and resume. |

### Writing

| Setting | Default | Why |
|---|---|---|
| `overwrite=` | `False` | An existing file is never replaced by accident. |
| Atomic publish | always | Every write goes to a temp file renamed into place when complete, so a failure or Ctrl-C never leaves a partial file. |
| `TORCHFITS_FSYNC` | unset | Atomic but not synced, as in 1.3: an `fsync` per write costs milliseconds; set it to `1` for durability against power loss. |
| `checksum=` | `False` | `DATASUM` / `CHECKSUM` cost a pass over the data; opt in when the file is archived or shared. |

### Platforms

**Windows is not supported in 1.4.0rc1** (no wheels and no required CI
lane; the Python file layer has portable fallbacks, but the native code is not
yet ported to Windows' LLP64 integer model and file APIs). Windows
support is planned before the final 1.4.0; until then astropy and fitsio
remain the options on Windows.

---

## Verification

To verify that your installation matches your current Python and PyTorch runtime:

```python
import torch
import torchfits

print("torchfits version:", torchfits.__version__)
print("PyTorch version:", torch.__version__)
print("CUDA GPU available:", torch.cuda.is_available())
print("Apple MPS available:", torch.backends.mps.is_available())
```
