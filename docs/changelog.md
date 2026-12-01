# Changelog

All notable changes to torchfits are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## [1.4.0rc2] — 2026-11-30

### Fixed
- packaging: Verify offline rebuilds and gate release promotion
- ci: Run native and spawned-worker checks portably
- table: Honor CFITSIO drivers and the writer retry budget
- cli: Protect batch inputs and preserve copied table bytes
- io: Retain FITS metadata and unrelated cached readers
- header: Validate blank commentary before writing
- http: Keep range reads usable when TCP_NODELAY is refused

## [1.4.0rc1] — 2026-11-30

### Highlights

1.4.0 makes torchfits a complete FITS library for machine learning at
scale: batched, device-resident pre-processing; remote and object-store
sources with a managed node-local cache; tables and images larger than
memory, read and written out of core; the FITS 4.0 structures 1.3 refused;
and a CLI that replaces fpack, funpack, fitsverify and the common ftools and
STILTS tasks. Every file torchfits writes is still byte-compatible with
CFITSIO, astropy and fitsio.

#### ML pre-processing

- **Batched, device-resident transforms.** Every transform takes a
  `(B, C, H, W)` batch -- statistics per image and band -- on CPU, CUDA or
  MPS with no per-sample loop and no host synchronisation, so a pipeline
  runs on the GPU right after the copy; `rgb()` takes batches too. Robust
  statistics are much faster: images above 131,072 pixels take their median,
  MAD and percentiles from a seeded stratified subsample (`exact=True` for
  the full-frame value), `MeshBackgroundSubtract` estimates every tile of
  every image in one pass, and IRAF zscale samples without sorting the
  frame. On 8 × 2048 × 2048 `float32` (CPU) the mesh background is ~30×
  faster and the robust normalizers 4–9×, all within documented tolerances
  of astropy and photutils.

  ```python
  from torchfits.transforms import ArcsinhStretch, Compose, RobustNormalize

  pipeline = Compose([ArcsinhStretch(a=0.1), RobustNormalize()])
  x = pipeline(batch.to("cuda", non_blocking=True))  # (B, C, H, W)
  ```

- **Astronomy-aware augmentation.** `RandomFlip`, `RandomRot90`,
  `RandomDihedral`, `RandomCrop`, `RandomCutout`, flux-conserving `Rebin`
  and `IvarNoise` (noise drawn from the payload's own inverse variance) run
  on a whole `(B, C, H, W)` batch with one draw per sample and no host
  synchronisation, are seedable (`generator=`), and move `ivar`, `mask` and
  a `dq` bitfield with the flux: `Rebin` sums the flux, adds the variances
  and ORs the flags; `RandomCutout` marks what it blanks as masked.

  ```python
  from torchfits.transforms import Compose, IvarNoise, RandomCrop, RandomDihedral

  augment = Compose([RandomCrop(64), RandomDihedral(), IvarNoise(0.5)])
  batch = augment({"flux": flux, "ivar": ivar, "mask": mask})
  ```

- **Loader to device.** `make_loader(ds, device="cuda")` yields batches
  already on the GPU: pinned host batches, `non_blocking` copies on a side
  stream one step ahead of the model, and `device_transform=` to run
  batched transforms on the copy. `pad=True` pads variable-length spectra
  and cutouts with a validity mask, `bucket_by=` batches equal shapes
  without padding, and `seed=` makes the shuffle and worker seeds replay
  exactly.

  ```python
  from torchfits.data import FitsSpectrumDataset, make_loader

  loader = make_loader(
      FitsSpectrumDataset(paths), batch_size=64, pad=True, seed=0, device="cuda"
  )
  ```

- **Multi-band, multi-HDU samples.** `FitsMultiBandDataset` assembles
  science, uncertainty (`ivar`, `variance` or `sigma`), validity mask and DQ
  planes per band from one multi-extension file or several files per
  sample, registers bands by `EXTNAME` and `EXTVER` (`Band("chip2",
  sci=("SCI", 2), sigma=("ERR", 2), dq=("DQ", 2))`), checks every plane is
  pixel-aligned, and names the file, HDU, band and plane in every error.
- **Lazy map-style tables.** `FitsTableDataset(path, lazy=True)` reads
  cached row blocks on index (`block_rows=`, `cache_blocks=`) instead of the
  whole table up front: shuffled training on a catalog that does not fit in
  memory.
- **Less overhead per item.** Dataset items read flux and companion HDUs in
  one call (a FLUX/IVAR/MASK spectrum item is about 5× faster), a
  `FitsTableDataset` batch is gathered per column (about 25× faster), and an
  image dataset's `DataLoader` batch is fetched without per-item dispatch
  (`__getitems__`): a warm epoch over 64 × 64 stamps spends about 3 µs per
  item in the dataset and collation on top of the read, was about 6 µs.
- **Per-survey recipes and a "GPU never idle" benchmark.**
  `examples/example_ml_survey_recipes.py` and the "Survey recipes" section of
  the ML guide give the dataset spec and a batched augmentation pipeline for
  HST, JWST, Euclid, Rubin, Legacy Survey, SDSS and DESI products, with the
  measured loader throughput; `FitsSpectrumDataset(row=...)` accepts a 1-D
  wavelength HDU shared by every row (DESI `B_WAVELENGTH`).
  `examples/bench_training_loop.py` times a training step fed by
  `make_loader(device=...)` against a perfect in-memory loader on four
  reference workloads (cutouts/ResNet-18, MEF tiles/U-Net, spectra/1-D CNN,
  catalog `where=`/MLP).

#### Remote and cached fetching

- **Remote sources, staging and a managed cache.** Datasets and the new
  `torchfits.stage()` read from `s3://`, `gs://` and `az://` object stores
  (S3-compatible endpoints such as MinIO, Ceph and CANFAR/Arbutus included;
  `pip install 'torchfits[cloud]'`), HTTP(S), VOSpace and shared
  filesystems (`$PROJECT`, Lustre, GPFS, `/arc`). `stage()` fetches a
  working set in parallel to node-local storage, detected from
  `$SLURM_TMPDIR`, a PBS/LSF/SGE job's `$TMPDIR` or CANFAR `/scratch` (or
  `TORCHFITS_LOCAL_CACHE`), one fetch per node, with a manifest;
  `make_loader(..., stage=True)` does it before the first epoch. The cache
  has a size budget with LRU eviction and pinning
  (`TORCHFITS_CACHE_MAX_BYTES`), offline mode (`TORCHFITS_OFFLINE=1`),
  retries with backoff that resume partial transfers, `DATASUM`
  verification, and a `torchfits cache` command (`ls`, `du`, `stage`,
  `derive`, `verify`, `prune`, `pin`, `unpin`). Small files are fast too:
  HTTP(S) downloads reuse pinned keep-alive connections, and a file of
  1 MiB or less is fetched into memory and promoted by one thread. Over a
  20 ms / 100 MB/s link, staging 128 small files takes 0.11-0.15 s from HTTP
  and 0.13 s from S3 (fsspec: 0.14 s; s5cmd: 0.15 s), and a cold DataLoader
  epoch over them 0.15 s (fsspec staging plus fitsio: 0.15 s).

  ```python
  import torchfits

  torchfits.cache.set_cache_policy(max_bytes="500G")
  staged = torchfits.stage(
      [f"s3://survey/tiles/{i:05d}.fits" for i in range(1000)],
      workers=16,
      pin=True,
      manifest="staged.json",
  )
  ```

- **Partial remote reads.** Reading an `http(s)://` URL or an object-store
  URL (`s3://`, `gs://`, `az://` with `torchfits[cloud]`) fetches only the
  bytes the call needs, by concurrent Range requests over keep-alive
  connections: the headers up to the HDU read, then that HDU's data, the
  rows a cutout covers (any BITPIX, scaled, unsigned, cubes), only the tiles
  a cutout of a tile-compressed image intersects, or a table's row window
  of the projected and `where=` columns plus their variable-length heap
  cells. `read`, `read_tensor`, `read_hdus`, `read_subset`,
  `open_subset_reader`, the header readers, `table.read` / `read_torch` /
  `scan` / `scan_torch` and `torchfits cutout` all do it, with results
  identical to a full download; remote scans fetch window by window, one
  window ahead. Fetched ranges stay in a byte-range cache
  (`TORCHFITS_RANGE_CACHE`, 256 MiB budget) keyed by the file's version.
  Over a 20 ms / 100 MB/s link: a 256 x 256 cutout of a 65 MB RICE image is
  74 ms and 0.3 MB cold, 3.6 ms warm (a full download: 0.9 s; astropy +
  fsspec `.section`: 0.57 s and 4.2 MB); a 1 % row window of a 184 MB table
  is 76 ms and 1.9 MB (astropy + fsspec: 2.7 s and the whole table). A cold
  whole-image or MEF-extension read is one to three requests, where 1.3
  sent about forty.

  ```python
  base = "https://archive.example.org/survey"
  stamp = torchfits.read_subset(
      f"{base}/tile_0421.fits.fz", "SCI", 1000, 2000, 1256, 2256
  )
  rows = torchfits.table.read(f"{base}/catalog.fits", row_slice=(10**6, 10**6 + 10**4))
  ```

- **Fewer requests for remote cutouts of wide images.** A cutout reads
  each plane's rows as one range while fewer than 256 KiB separate two row
  segments: a 64-row cutout of a 20000-pixel-wide `float32` image over
  HTTP is 2 requests instead of 65.

- **Decoded cache layouts.** A warm epoch no longer decompresses tiles or
  byte-swaps: `stage(..., decode="blocks")` (or `cache_layout="blocks"` on
  the image, tensor, cube, multi-band and table datasets, derived on
  first use) keeps a decoded
  copy of each file in the cache as native-endian, page-aligned arrays with
  a checksum per block, and an image read maps its pages with no copy (a
  table read copies out only the rows it serves); with
  `make_loader(..., device="cuda")` a batch goes from the page cache into
  pinned memory and on to the GPU. `decode="fits"` keeps an uncompressed
  FITS copy any tool reads instead (tile-compressed images and tables
  expanded). Decoded entries follow the source's version, count in the
  cache budget and serve offline without the raw download. On a CPU, an
  epoch over 48 RICE-compressed 1024 x 1024 images takes 55 ms instead of
  303 ms (the speed of an in-memory list of tensors).

  ```python
  urls = [f"s3://survey/cutouts/{i:06d}.fits.fz" for i in range(100_000)]
  torchfits.stage(urls, decode="blocks", pin=True)
  ds = FitsImageDataset(urls, hdu=1, cache_layout="blocks")
  ```

- **Cache observability.** `torchfits.cache.get_cache_stats()` reports
  cache misses, time to first byte, the partial-read (byte-range) counters
  and a per-source table (`remote_sources`: transfers, bytes, throughput and
  mean time to first byte per `scheme://host`), and every transfer is logged
  at `DEBUG` on the `torchfits.cache` logger, so a slow epoch shows whether
  it waits on the network and on which source.

#### Performance

- **Parallel tile compression.** Reads of RICE, GZIP, PLIO and HCOMPRESS
  images (full and large cutouts) decode their tiles on several threads,
  and compressed writes (`write(compress=...)`, `torchfits compress`)
  encode them on several threads: on 4 cores a 4096x4096 RICE `int16` read
  takes 38 ms (was 115 ms; fitsio 246 ms) and a `float32` RICE write 195 ms
  (was 611 ms; fitsio 1007 ms). HCOMPRESS tiles are coded concurrently too
  (the vendored CFITSIO's HCOMPRESS coder no longer runs under its global
  lock): a 4096x4096 `int16` read takes 120 ms (was 360 ms; fitsio 915 ms)
  and a write 90 ms (was 255 ms; fitsio 860 ms). Pixels are identical and
  compressed files byte-identical to a one-thread run for a fixed
  `dither_seed`. `torchfits compress -j N` sets the thread count;
  `TORCHFITS_NUM_THREADS` caps it everywhere.
- **Faster writes.** Uncompressed image and table writes no longer go
  through CFITSIO's per-column, 28.8 kB-chunk path: images are written
  big-endian in ~1 MiB chunks, fixed-width table columns row-packed, header
  cards and `checksum=True` stamped in the same handle, and an overwrite
  swaps the new file in instead of renaming over the old one (which made
  ext4 flush it). Against 1.3.3 on Linux: a 1024x1024 `float32` overwrite
  5.8 -> 1.3 ms (fitsio 3.0), with 50 header keys 10 -> 1.7 ms, with
  `checksum=True` 7.8 -> 2.8 ms; a 1e6-row table of numbers 66-80 -> 6-8 ms
  and with string and vector columns ~450 -> ~26 ms (fitsio ~230 and ~410).
  Files are byte-identical to before.
- **Native `where=`.** `table.read`, `table.scan`, `table.read_torch`,
  `table.scan_torch(where=...)` (new) and the table datasets evaluate a
  conjunction of integer and float comparisons natively, one row window at
  a time, gathering only the matching rows, with the same rows and dtypes as
  the torch evaluator (TNULL, unsigned and signed-byte columns, float
  literals on integer columns); Arrow reads never import PyTorch. On a
  10M-row, 300 MB table: a 0.1 % selection of every column 117 -> 26 ms
  (peak +78 -> +2 MB over the result), of one column 59 -> 19 ms, a 50 %
  selection of every column 406 -> 287 ms.
- **Faster variable-length columns.** The heap is read in a few large reads
  and split into rows natively, instead of one CFITSIO call per row; Arrow
  reads build their list arrays from the flat values, `read_torch` row
  tensors are views of one buffer, and `device=` moves a column's values in
  one transfer. Reading a 1e5-row table with a `PJ` column: `table.read`
  ~55 -> ~3 ms, `read_torch` ~145 -> ~63 ms (fitsio ~113 ms, astropy
  ~550 ms).
- **Faster small reads.** A repeated `torchfits.read()` of the same small
  image (by index, by `EXTNAME`, or a list of HDUs) skips straight to the
  native read: about 12 µs for a 10×10 image, was about 27 µs, where
  `fitsio.read` takes about 22 µs. `mmap=False` column projections read the
  table in parallel tiles.

#### FITS format

- **Streaming table writes.** `torchfits.table.writer()` writes a FITS table
  one batch at a time and publishes it atomically on close; `table.write`
  takes a stream of batches (a `RecordBatchReader`, a generator, Parquet
  `iter_batches()`) the same way, and `torchfits convert --to fits` streams
  through it. `table.writer(path, append=True)` adds the table as a new HDU
  of an existing file, `quantize=` works on streams (the scale fixed by the
  first batch), and an integer column with nulls gets a `TNULL` the first
  batch does not use.

  ```python
  import pyarrow.parquet as pq
  import torchfits

  batches = pq.ParquetFile("huge.parquet").iter_batches(batch_size=100_000)
  torchfits.table.write("huge.fits", batches)

  with torchfits.table.writer("bright.fits", extname="BRIGHT") as w:
      for batch in torchfits.table.scan("huge.fits", where="MAG < 18"):
          w.write(batch)
  ```

- **Streaming image writes.** `torchfits.image.writer()` writes a mosaic or
  cube larger than memory section by section -- row bands, cube planes, or
  boxes anywhere in any order for uncompressed images; bands of whole tile
  rows for tile-compressed ones, encoded on all cores -- and publishes it
  atomically on close, with `checksum=True` stamped then. The result matches
  `write()` of the whole array (byte-identical uncompressed files and
  compressed data for a fixed `dither_seed`), `int_to_float=True` (fpack
  `-i2f`) included. An 8192 x 8192 `float32`
  mosaic in 512-row bands takes as long as `write()` of the array (0.12 s
  uncompressed, 0.76 s RICE_1 on 4 cores) at ~50 MiB peak memory instead of
  ~530 MiB; a 4.3 GB mosaic streams at +0.14 GB peak RSS.

  ```python
  with torchfits.image.writer(
      "mosaic.fits.fz", (8192, 8192), torch.float32, compress="RICE_1"
  ) as w:
      for y in range(0, 8192, 512):
          w.write(make_band(y))  # (512, 8192)
  ```

- **In-place image updates.** `torchfits.write_subset(path, data, start,
  hdu=...)` overwrites a box of an uncompressed image in an existing file
  without rewriting it: values go through the HDU's `BSCALE`/`BZERO`/`BLANK`
  and unsigned conventions, `DATASUM`/`CHECKSUM` are updated from the bytes
  replaced, and cached copies are dropped. In place (not atomic) by default;
  `atomic=True` publishes an edited copy instead.
- **Tile-compressed tables.** Tables compressed with `fpack -table`
  (`ZTABLE`, FITS 4.0 section 10.3) read as the table they store on every
  table path, decoding only the row tiles and columns a read needs, on all
  cores (a remote read fetches only those tiles' blocks); `table.write(..., compress=True)` (or a codec, or a per-column
  dict) and `table.writer(..., compress=...)` write them, and
  `torchfits compress --table` / `--table-only` and `decompress` replace
  `fpack -table` / `funpack` (byte-exact round trip, same file size). On a
  1M-row, 59 MB catalog: compress 0.35 s (fpack 0.85 s), expand 0.11 s
  (funpack 0.3 s), a full cold `table.read` 0.12 s (funpack + fitsio
  0.41 s); a stream past 2^31 rows writes at 0.6 GB peak RSS.

  ```python
  torchfits.table.write("cat.fits.fz", columns, compress=True)
  torchfits.table.read("cat.fits.fz", columns=["RA", "DEC"], row_slice=(0, 1000))
  ```

- **Variable-length heaps past 2 GiB.** Table writers switch a
  variable-length column to 64-bit `Q` heap descriptors when its heap passes
  2^31 - 1 bytes: `table.write`, the streaming `table.writer()`,
  `append_rows` / `insert_rows` / `update_rows` (which widen an existing `P`
  table on a temp copy published atomically) and `insert_column` /
  `replace_column`. 1.3 stopped with a CFITSIO overflow error. A `schema=`
  `1QJ` format asks for `Q` up front.
- **N-D table cells.** A `(N, d1, d2, ...)` column is written with `TDIM`;
  `shape_cells=True` reads such columns back with their cell shape (tensors,
  nested Arrow lists, Polars `Array`). String arrays too: an `(N, d1, ...)`
  array of strings is written as `nA` with `TDIM = '(w,...)'` and reads back
  as nested lists of strings (or a `(N, ..., w)` `uint8` tensor), and the
  `TDIM` survives an Arrow round trip. Nulls inside vector and N-D Arrow
  cells no longer turn the column variable-length: `table.write` and the
  streaming `table.writer` store them as NaN (floats) or a `TNULL` sentinel
  (integers) in the fixed `TFORM`. Boolean nulls -- scalar, or in vector
  and N-D cells of one shape -- are written as the FITS logical null (byte
  `0`, as CFITSIO writes it) instead of failing; torchfits, astropy and
  fitsio all read it back as `False`. A null inside a variable-length
  boolean cell is refused, naming the column (a whole null cell is still
  written as an empty cell).
- **Random groups, `A3DTABLE`, `INHERIT`, long strings.** Random groups
  (UVFITS) read: `torchfits.read(path, hdu=0)` returns a `RandomGroups` with
  the data as a `(GCOUNT, ...)` tensor and the group parameters by name
  (`PSCALn` / `PZEROn` applied, same-named parameters summed), and `open()`,
  `read_shape()`, `read_hdu_type()` (`"RANDOM_GROUPS"`) and
  `torchfits info` describe the HDU (1.3 refused it). Legacy
  `XTENSION = 'A3DTABLE'` (and `'3DTABLE'`) HDUs read as binary tables on
  every path. `read_header(..., inherit=True)`, `open(..., inherit=True)`
  and `torchfits header --inherit` apply the `INHERIT` convention (off by
  default). Long string values written as `CONTINUE` chains declare
  `LONGSTRN` (clean under fitsverify) and keep their comment on read;
  `HIERARCH` keywords round-trip card for card. `write_checksums()` and
  `torchfits setkey` reuse header padding in place and, when a header must
  grow, replace the file atomically instead of shifting its data inside it.
  A header with 150k `HISTORY`/`COMMENT` cards writes ~1.6x faster (300 ->
  180 ms) and reads ~10 % faster.
- **fpack-style compression controls.** `tile_shape=`, `quantize_level=`,
  `quantize_method=`, `dither_seed=` and `int_to_float=` on `write`,
  `write_tensor`, `insert_hdu` and `replace_hdu`; `-t/--tile`, `-q`,
  `--quantize-method`, `--dither-seed` and `--int-to-float` on
  `torchfits compress`.

  ```python
  torchfits.write(
      "sky.fits.fz",
      image,
      compress="RICE_1",
      tile_shape=(128, 128),
      quantize_level=16,
      dither_seed=42,
  )
  ```

- **FITS time columns as timestamps.** `time_columns=True` (or column
  names) on `table.read`, `table.scan`, `table.reader`, `table.schema`,
  `table.to_pandas` / `to_polars` / `read_polars` and the root `to_arrow` /
  `to_pandas` / `to_polars` reads `TIME` / `MJD` / `JD` columns as Arrow timestamps from
  `TIMESYS`, `MJDREF[I/F]`, `TIMEUNIT`, `TIMEZERO` and `TUNITn` (FITS 4.0
  section 9; matches astropy's time arithmetic to the nanosecond). `UTC` is
  a `tz="UTC"` timestamp with leap seconds counted; `TT`, `TAI`, `TDB`, ...
  are naive timestamps whose scale stays in the field metadata.

  ```python
  events = torchfits.table.read("events.fits", time_columns=True)
  ```

- **Random groups write.** `torchfits.write(path, groups)` writes a
  `RandomGroups` (or a UVFITS `HDUList` opened with `torchfits.open`, its
  extensions included) as a `GROUPS = T` primary that reads back
  identically in torchfits and astropy and passes fitsverify.
- **Grouping tables.** `torchfits.table.group_members(path)` lists the
  members of a `GROUPING` table (the HEASARC convention), each resolved to
  the `(path, hdu)` that `torchfits.read` takes.

The [format coverage table](https://astroai.github.io/torchfits/compatibility/#fits-format-coverage)
lists every FITS structure and convention with the tests that cover it.

#### CLI

- **Parity with CFITSIO, ftools, fitsverify and STILTS.**
  [CLI recipes](https://astroai.github.io/torchfits/cli-recipes/) map each
  common fpack/funpack, imcopy, fitscopy, fitsverify, ftools, astropy script
  and STILTS task to its torchfits command. New:
  `torchfits convert --row-slice START:STOP` (fitscopy `[#row ...]`, STILTS
  `head`/`rowrange`), several input tables appended into one output
  (`ftmerge`, STILTS `tcat`), `torchfits copy -e` to extract HDUs into a new
  file (`imcopy 'mef.fits[3]'`), `torchfits table -c` (ftlist `columns=`),
  `torchfits setkey --checksum` (`fitscheck --write`), and
  `torchfits diff --ignore-keyword`, `--ignore-comment`, `--ignore-hdus`,
  `--ignore-fields`, `--rtol` / `--atol` (fitsdiff `-k`, `-c`, `-u`, `-f`,
  `-r`, `-a`).
- **`verify` everywhere.** `torchfits verify` checks the structure of gzip,
  bzip2 and `http(s)://` files too, and `verify --strict` adds fitsverify's
  header and structure checks (mandatory keywords and their order,
  fixed-format and typed values, keyword placement, table column
  consistency, fill bytes, bytes after the last HDU), with the same verdict
  as fitsverify on the harness corpus and on every deliberately broken
  fixture.
- **Batch progress.** The multi-file commands take `--progress`
  (`[k/N] INPUT` on stderr, stdout stays machine-readable); a Ctrl-C leaves
  only complete outputs. Inside each input, `compress` reports the tiles
  of each image stored (every codec, any `-j`) and `verify` the bytes
  checksummed per HDU, once a second -- for every input in flight under
  `-J` workers. The output files are the same with and without it.
- **CLI commands start without PyTorch.** `compress`, `decompress`,
  `cutout`, `diff`, `stats` and `convert` (table to FITS) move pixels as
  NumPy arrays and no longer import `torch` (~1 s), like `info`, `header`,
  `verify`, `copy` and `setkey` already did; their output files are
  unchanged. On a 4k x 4k `int16` image `compress` takes 0.27 s instead of
  1.22 s (fpack 0.16 s), `decompress` 0.22 s instead of 1.12 s (funpack
  0.15 s), a 2000 x 2000 `cutout` 0.21 s instead of 1.14 s, `diff` of two
  64 MB images 0.29 s instead of 1.34 s (fitsdiff 0.54 s) and a 100k-row
  `convert --row-slice` 0.19 s instead of 1.39 s. Files with binary tables
  included: `compress` and `decompress` copy their tables byte for byte
  without reading them. In Python, `write()` of an HDU list opened from a
  file, or of NumPy images, no longer imports `torch` either.
- **VOTable output.** `torchfits convert cat.fits cat.vot` (or `--to
  votable`) and `torchfits.table.write_votable()` write a VOTable 1.4
  document, streamed batch by batch, with exact datatypes, `TUNITn` units,
  `TDIMn` array shapes, null cells and UTC timestamps (STILTS `tcopy
  ofmt=votable`).
- **Header templates.** `torchfits setkey --template FILE` applies the
  edits of a file in `fthedit @file` / CFITSIO template syntax (`KEY = value
  / comment`, `-KEY`, `-OLD NEW`, `HISTORY`, `COMMENT` and blank-keyword
  lines) in file order, validated together before anything is written; an
  error names the file and line.
- **fpack -T, -F and -D.** `torchfits compress -T` reports every codec's
  ratio and time on each input, compressing it as `compress` would with the
  same options, without writing anything (`--json` for records); `-F`/`--in-place` rewrites each input under its own name
  (atomically), and `-D`/`--delete-input` deletes each input once its
  output is complete (every path is an input, written beside itself as
  `NAME.fz`; an input still running at Ctrl-C is kept). `decompress` takes
  `-F` and `-D` as funpack does.
- **Each command imports only its own code.** The `torchfits` entry point
  no longer imports all fifteen command modules (sixteen commands) before
  parsing: `import torchfits.cli.main` takes ~12 ms instead of ~70 ms, and a
  command loads only its own module (`torchfits info --help` 50 ms instead
  of 100 ms). `torchfits --help`, and a missing or unknown command, still
  list every command.

#### Usability

- **Header edits in one call.** `torchfits.update_header(path, {"OBJECT":
  "NGC 1234"}, hdu=0)` sets, deletes (`delete=`), renames (`rename=`) and
  appends `HISTORY`/`COMMENT` lines in place, on the same code path as
  `torchfits setkey`: the cards go into the header padding when they fit
  (same inode, no other byte moves), else the file is replaced atomically;
  `CHECKSUM`/`DATASUM` stay valid; structural keywords are refused before
  anything is written. Converting a table is one call too:
  `torchfits.table.write_parquet("cat.parquet", "cat.fits", where=...)`.

  ```python
  import torchfits

  torchfits.update_header("science.fits", {"OBJECT": ("NGC 1234", "target")})
  ```

- **Errors that say what to do.** Every user mistake names the file, the
  HDU and the column or keyword, and suggests the fix (`did you mean
  'FLUX'?`, the table's columns, the call that reads that HDU). New typed
  exceptions, each also the built-in type 1.3 raised:
  `UnknownColumnError` and `ColumnExistsError` (`KeyError`, `ValueError`),
  `FITSFormatError` (not a FITS file, empty, bad header),
  `TruncatedFITSError` (an interrupted download or copy, naming the
  incomplete HDU), `HDUTypeError` (an image given to a table call, or the
  reverse), `KeywordNotFoundError` (`read_keys`, `header[key]`). A write
  into a missing or read-only directory names the directory, and an image
  dtype FITS cannot store names the conversion.
- **Progress and cancellation.** `table.write(..., progress=)` reports rows
  written as a stream is consumed (a `torchfits.Progress` event; raising
  from it cancels the write with nothing published), and `stage(...,
  progress=)` reports sources staged as a `torchfits.staging.StageProgress`,
  a `torchfits.Progress` with the per-source details added, so one callback
  type serves both. A Ctrl-C anywhere in a write or a CLI
  batch leaves only complete outputs and no temp files.
- **Typed for users.** Code calling the public API passes `mypy --strict`:
  `read_header()` returns `Header`, `read_tensor()` / `read_subset()` a
  `torch.Tensor`, `read_batch()` a list of them, the reusable readers their
  classes, `table.writer()` a `torchfits.table.TableWriter` (plain or
  `compress=`), `time_columns=` is typed `bool | str | Sequence[str]`, and an `HDUList` is iterable for type checkers.
- **Notebook reprs.** A header prints as FITS cards (the `torchfits header`
  layout; `repr` stops after 40 cards, `print(header)` shows all), a
  `TableHDURef` always shows its column count, and a tile-compressed image
  shows its codec next to the image geometry (`float32 (RICE_1)`).
- **Correctness.** A sweep of silent-wrong-result and partial-output bugs:
  NaN pixels survive quantized compression, repeated `TTYPE` names no longer
  drop columns, every CLI output is written atomically, 64-bit `arith` is
  exact, `verify` catches truncated files, and a write that fails when
  CFITSIO flushes (full disk) raises instead of reporting success.
- **`row_slice=` on every table read.** `torchfits.read`,
  `table.read_torch`, `FitsTableDataset` and `FitsTableIterableDataset` take
  the same 0-based `row_slice=` as `table.read`, `table.scan`,
  `table.scan_torch` and `table.reader` (`start_row` / `num_rows` keep
  working and select the same rows; on `torchfits.read` an image HDU or a
  list of HDUs refuses it). On the datasets the window is applied before
  `where=`, and workers and ranks shard it.
- **One base class for torchfits errors.** `torchfits.TorchFitsError` is a
  base of every exception torchfits raises on purpose (`HDUNotFoundError`,
  `FITSFormatError`, `UnknownColumnError`, `QuantizeError`, the cache and
  remote errors, ...), so `except torchfits.TorchFitsError` catches them all;
  each keeps its built-in bases. `QuantizeError`, `TransientFetchError`,
  `SourceAuthError`, `HttpBlockedError` and the cache errors
  `OfflineError`, `CacheFullError` and `IntegrityError` are exported at the
  root (the cache errors stay importable from `torchfits.cache`).
- **Documentation.** Migration guides from
  [astropy](https://astroai.github.io/torchfits/migrate-astropy/) and
  [fitsio, CFITSIO and the FITS tools](https://astroai.github.io/torchfits/migrate-fitsio/),
  a [cookbook](https://astroai.github.io/torchfits/cookbook/) of the common
  FITS tasks and a
  [performance guide](https://astroai.github.io/torchfits/performance/),
  all executed by the docs tests; every public exception, return type, CLI
  flag, exit code and environment variable is documented and checked.

Runnable examples for each feature:
`example_table_streaming_write.py`, `example_table_where_streaming.py`,
`example_lazy_table_dataset.py`, `example_fpack_compression.py`,
`example_tdim_cells.py`, `example_decode_errors.py`,
`example_ml_survey_recipes.py`.

### Behaviour changes

The full list, with what to change, is in
[Compatibility → Upgrading from 1.3](https://astroai.github.io/torchfits/compatibility/#upgrading-from-13).

#### Errors

- Error types and messages (all still instances of the 1.3 types): a
  non-FITS, empty or truncated file raises `FITSFormatError` /
  `TruncatedFITSError` (`OSError` and `RuntimeError`); a table call on an
  image HDU, or `read_shape` / `read(mode="image")` on a table, raises
  `HDUTypeError` (`TypeError` and `RuntimeError`); `torchfits.read(...,
  columns=[unknown])` and a `where=` naming an unknown column raise
  `UnknownColumnError` (was `RuntimeError` / `ValueError`); `read(hdu=1.5)`
  raises `TypeError` (was `RuntimeError`). `table.schema()` of an image HDU
  with pixels raises `HDUTypeError` instead of returning an empty schema.
  Messages changed wording; code that matched the old text needs updating.
- `compress="PLIO_1"` on a floating-point image raises `ValueError` (still a
  `RuntimeError`) before anything is written, like the other codec refusals,
  from `write` and `image.writer`; `write` no longer wraps
  it in "Failed to write FITS file".
- `fits_collate_fn` raises `ValueError` (not `RuntimeError`) for a ragged
  batch, naming the field and suggesting `pad=True`; it now collates
  `Payload` samples and payload dicts with `state` / `meta`.

#### Reading

- **Breaking: string columns decode strictly.** A byte the encoding cannot
  decode raises `UnicodeDecodeError` naming the column, on every read path
  and in `where=` string comparisons. 1.3 dropped such bytes silently. Pass
  `encoding="latin-1"` (or the file's real encoding), or
  `decode_errors="ignore"` for the old result (`"replace"` keeps U+FFFD).
- A tile-compressed table (`ZTABLE`) reads as its uncompressed table instead
  of its raw tile columns; table mutations refuse it (`ValueError`), and
  `torchfits header` keeps showing its stored cards. A compressed table whose
  header claims more decoded bytes than its file (or a tile more than its
  compressed bytes) can expand to is refused as corrupt before anything is
  allocated. `fpack -table` output of a table with a `THEAP` card (heap at
  `THEAP`, gap not counted in `PCOUNT`) reads, as with `funpack`.
- A list of URLs given to `read(..., mmap=True)` or `read_batch()` is read
  partially, URL by URL (CFITSIO's batch reader downloaded every file
  whole), and `torchfits.open()` of an object-store or VOSpace URL opens its
  whole-file cache entry (it raised "file not found"). Which remote calls
  read partially and which download is tabulated in
  [Remote sources](https://astroai.github.io/torchfits/api-remote/#partial-reads-and-whole-downloads).
- A URL with a scheme torchfits cannot read (`sftp://`, a misspelled
  scheme) raises a `ValueError` (also `OSError` / `RuntimeError`) naming the
  scheme and the supported ones, instead of CFITSIO's "could not find
  driver"; `stage()` no longer looks it up as a relative path. A header
  keyword with a character FITS does not allow (`BAD=K`, `A*B`) or an empty
  one raises `ValueError` naming it (1.3 wrote `BADK`). Big-endian numpy
  images and table columns are written (1.3 raised a "byte order"
  `ValueError` or `std::bad_cast`).
- A repeated `TTYPE` column is named `COL<n>` on every read path.
- `num_rows` raises on a malformed `NAXIS2` instead of returning 0.
- Variable-length reads: `P` descriptors are read unsigned, as CFITSIO
  writes them, so a `P` heap between 2 and 4 GiB reads (also in compressed
  tables, which 1.3 refused as "negative array descriptor"); descriptors
  that share heap cells may decode to at most the heap's size (or 256 MiB),
  past which the read raises "Invalid VLA geometry" instead of allocating.
- A read never pairs one file version's cached shape, dtype, scaling or
  `EXTNAME` index with another version's bytes: a file rewritten in place
  (or replaced, or changed through a hard link) is read as the new file at
  once, not after the 1 s metadata validation window, and the read cache
  never serves a result read from a file version the path no longer names.

#### Writing

- A variable-length character column (`schema={"S": {"format": "PA"}}`)
  takes `str` / `bytes` cells in `table.write` and `table.writer` (it failed
  with a bare `std::bad_cast`), and `table.writer` no longer crashes on its
  second batch of such a column.
- `TensorHDU(header=...)` without data writes a header-only (`NAXIS = 0`)
  HDU, in an `HDUList` or in a list passed to `write()` (it failed with "No
  file handle available"); a list passed to `write()` may now hold
  `TensorHDU`s with data too.
- `append_rows` / `insert_rows` fill an omitted float column with NaN (was
  0).
- Streamed table writes (`table.writer`, `table.write` of batches): an
  integer column with nulls in its first batch gets an automatic `TNULL`
  (was `ValueError` without `schema=`), and `quantize=` is accepted (was
  `ValueError`). A first batch whose quantized column holds a single value
  warns (`UserWarning`; every later value would be stored as it), and one
  with no finite value raises `QuantizeError` naming the column.
- Quantized float compression keeps NaN pixels (1.3 wrote garbage values).
- A write that fails when CFITSIO flushes its buffers (full disk, file-size
  limit) now raises; 1.3 reported success with the file's last blocks never
  written (vendored CFITSIO patch `flush-write-error`).
- Header cards that contradicted the data are no longer written: a
  `BZERO`/`BSCALE` in `header=` no longer shifts an `int8` image by 128,
  `BLANK` is dropped from float images (with a `UserWarning`). ASCII tables
  (`table_type="ascii"`) refuse NaN/infinite values and vector cells
  (`ValueError`; 1.3 wrote unreadable files or extra rows) and drop `TDIMn`
  header cards with a `UserWarning`.
- Writers refuse to publish over a directory (`IsADirectoryError`) or a
  FIFO, socket or device (`OSError`) at the output path and leave it as it
  was; this covers `table.write_parquet` / `write_csv` / `write_ipc`,
  `write_rgb_image` and every CLI `-o`, which before swapped the file in and
  hid a directory under a temp name. Temp files a killed writer left behind
  (`.<name>.<16 hex>.tmp.fits`) are removed by the next write into that
  directory once they are a day old.
- Row and column edits (`delete_rows`, `update_rows`, `insert_column`, ...)
  wait out reads of the same file running on other threads, and new reads
  of that file hold off for them (at most 0.5 s), so threads reading the
  file back to back no longer make the edit fail with "CFITSIO still
  reports the file as already open".
- `write_subset` on a file whose image data unit is truncated raises
  `OSError` before writing anything; `image.writer(...).write(start=...)` and
  `write_subset(start=...)` refuse `bool` indices with `TypeError` (`True`
  was taken as index 1).

#### Remote files and cache

- `read()`, `read_tensor()`, `read_hdus()`, the header readers and the
  table readers no longer hand an `http(s)://` URL to CFITSIO's network
  driver: they fetch byte ranges in Python (see Highlights). Errors name the
  URL and the HTTP status instead of CFITSIO's error stack, and redirects
  are followed the way remote downloads follow them (every hop re-checked by
  the SSRF guard, credentials dropped off-origin). `TORCHFITS_HTTP_PARTIAL=0`
  restores the whole-file path. A URL served with neither a strong `ETag`
  nor a `Last-Modified` is downloaded whole (a same-size change could not be
  detected), and `TORCHFITS_OFFLINE=1` also stops the byte-range requests.
- Transient fetch failures (dropped connections, timeouts, 429, 5xx) are
  retried 3 times with backoff (`TORCHFITS_FETCH_RETRIES`); a fetched FITS
  file whose `DATASUM` does not match is not cached and raises
  `torchfits.cache.IntegrityError` (`TORCHFITS_CACHE_VERIFY=0` to skip).
- A presigned URL's cache entry no longer depends on its signature (only the
  AWS/GCS/Azure signing parameters are ignored: `token=` and other query
  parameters still name distinct entries unless listed in
  `TORCHFITS_CACHE_KEY_IGNORE_PARAMS`).
- In a Slurm job (or CANFAR session) remote files are also copied to
  node-local storage (`TORCHFITS_LOCAL_CACHE=off` keeps 1.3's single cache).
- A process waits at most `TORCHFITS_LOCK_TIMEOUT` seconds (default 3600)
  for a cache lock, then raises `TimeoutError` naming the lock file; on
  filesystems without `flock` (Lustre `noflock`, NFSv3 without `lockd`) the
  cache logs one warning and works without cross-process locks instead of
  failing.
- Datasets prefetch up to 64 files ahead (16 until the files turn out to be
  1 MiB or less) with at most 64 transfers per process (before: 16 and 32),
  and an HTTP(S) body under 1 MiB records its resume validators only if the
  transfer fails, so a process killed mid-transfer fetches such a file again
  instead of resuming it.

#### Transforms

- Robust statistics of images above 131,072 pixels are sampled by default
  (`exact=True` restores full-frame values); `float16` / `bfloat16` input
  keeps its dtype through every transform; `FITSHeaderScale` honours
  `mask=` on bare tensors.

#### CLI

- `torchfits setkey` refuses a keyword CFITSIO would rewrite (`-k BAD=K`
  used to set `BADK`) and finds a `HIERARCH` keyword in any case
  (`--delete "eso det dit"`); deleting or renaming `CHECKSUM`/`DATASUM` is a
  usage error before any edit (it failed midway before), and a
  whole-file-compressed input (`.gz`) is refused with a message saying so.
- Atomic outputs; `convert --to fits` keeps the stored table layout and
  cards; exact, saturating 64-bit `arith` (a NaN into an integer image is
  exit 2); `BUNIT` / `DATAMIN` / `DATAMAX` dropped or checked when stale;
  strict-JSON `table` previews.
- `verify` exits 3 on a truncated file (now also a truncated `.gz` / `.bz2`
  file or URL, which 1.3 passed).
- `copy` refuses an INPUT with a CFITSIO `[...]` filter (exit 2) instead of
  silently copying the whole file.
- `compress --out-dir` names its outputs `NAME.fz` and `decompress
  --out-dir` drops a trailing `.fz`, as fpack / funpack do (1.3 kept the
  input name). `compress` keeps checksums like fpack (fresh
  `CHECKSUM`/`DATASUM` on HDUs that had them, the originals in
  `ZHECKSUM`/`ZDATASUM`) and `decompress` restores them (1.3 dropped every
  checksum); `decompress` drops fpack's default
  `EXTNAME = 'COMPRESSED_IMAGE'`; `compress --table-rows` without
  `--table`/`--table-only` is a usage error (1.3 ignored it). Both copy
  table HDUs byte for byte, as fpack / funpack do (1.3 re-encoded them from
  what it read: a scaled integer column with `TNULL` became `1D` floating
  point, and a table with a bit column made the command fail).
- `compress` writes `ZSIMPLE` just before `ZBITPIX`, where CFITSIO puts it:
  funpack can now expand a file whose primary image was compressed (it
  refused torchfits output with "1st key not SIMPLE or XTENSION").

#### Environment variables

- Removed: `TORCHFITS_VLA_HEAP_PREAD` (the bulk heap read it enabled is now
  the only VLA read path, for every heap layout).
- New: `TORCHFITS_HTTP_PARTIAL`, `TORCHFITS_RANGE_CACHE`,
  `TORCHFITS_RANGE_CACHE_BYTES`, `TORCHFITS_RANGE_CACHE_TTL`,
  `TORCHFITS_HTTP_RANGE_WORKERS`, `TORCHFITS_CACHE_MAX_BYTES`,
  `TORCHFITS_LOCAL_CACHE`, `TORCHFITS_OFFLINE`, `TORCHFITS_CACHE_VERIFY`,
  `TORCHFITS_FETCH_RETRIES`, `TORCHFITS_LOCK_TIMEOUT`,
  `TORCHFITS_CACHE_KEY_IGNORE_PARAMS`, `TORCHFITS_ALLOW_PRIVATE_HOSTS`,
  `TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES`,
  `TORCHFITS_HDU_OFFSET_CACHE_MIN_AGE_MS` and `TORCHFITS_FSYNC`; all are
  listed in
  [Environment variables](https://astroai.github.io/torchfits/architecture/#environment-variables).

### Upgrade notes

- **Most code runs unchanged.** The read and write calls of 1.3 keep their
  signatures and defaults, and every new exception subclasses the built-in
  type 1.3 raised, so `except` clauses keep working. Check the items below.
- **Non-ASCII string columns** now raise instead of losing bytes: pass the
  file's `encoding=` or `decode_errors="ignore"` (the 1.3 result).
- **Error messages** were rewritten; code that matches message text, rather
  than exception types, needs updating.
- **Rewrite files written by 1.3 with a quantizing codec from images that
  held NaN**: those pixels were stored as garbage.
- **Dependencies.** Python >= 3.11, PyTorch >= 2.12 (tested up to 2.15),
  NumPy >= 2.4.6 and pyarrow >= 26 (raised from 25). Object stores need the
  optional extra `torchfits[cloud]` (obstore); the base install does not.
- **Bundled CFITSIO** is 4.7.0, as in 1.3.3, now with 30 local patches (1.3.3
  carried 6): the thread-safety fixes that let tiles be coded in parallel,
  the flush-error fix, and bounds checks against hostile files. They are listed
  in `extern/patches/` and will be dropped as upstream releases carry them.
- **Platforms.** Linux (`x86_64`, `aarch64`) and macOS 14+ (`arm64`), as
  before.
  Windows is not supported in this release candidate (no wheels or required
  CI lane; planned before the final 1.4.0);
  use astropy or fitsio there. The Python file layer already runs without
  POSIX `pread`/`pwrite` and opens files in binary mode, and a manual Windows
  build lane is in place for the native port.
- **Decisions kept for 1.x.** `shape_cells=False` stays the default through
  1.x, and `NOT (...)` in `where=` keeps SQL three-valued
  logic with nulls.
- **Patch releases.** 1.4.1 and later carry only bug fixes (each with a
  regression test) and newer bundled CFITSIO; every patch release lists its
  fixes and its CFITSIO version. There is no 1.5; 2.0 is direct-to-GPU reads.

### Docs
- work: Park Windows until a user asks; CANFAR staging is /arc to /scratch
- work: Record the third review and what stays deferred
- cli: -F refuses gzip- and bzip2-wrapped inputs
- work: Re-anchor the Windows audit's line references
- Make the 1.4.0 claims match the third review's fixes
- work: Record the second review and what it deferred
- work: Windows port audit and plan
- work: Correct the tiny-write figure
- work: List the steps from 1.4.0rc1 to the final tag
- Plan everything incremental for 1.4.0; 2.0 is direct-to-GPU only
- roadmap: 1.3.3 shipped the DLPack/stable-ABI change; plan 1.4
- data: Document remote completeness checks and dataset edge cases

- cli: Fpack controls recipes; drop them from the roadmap
- transforms: List every exported name in the import block
- roadmap: Record the implemented 1.4 work and what is left
- cache: Document the cache layers and clear native metadata once
- io: State that a tensor must not be mutated while it is written
- architecture: List the HCOMPRESS encoder bounds patch
- architecture: Describe the vendored CFITSIO patches
- compatibility: Document tested scale limits and memory knobs
- api: Keep the HDU edit and streaming-write snippets runnable
- compatibility: Add an upgrading-from-1.3 note
- api: Match signatures to the code and link the 1.4 features
- examples: Add runnable examples for the 1.4 table, compression and dataset features
- roadmap: Close the narrow-table read and table-reader split items
- roadmap: Plan the 1.4.x line as the FITS release to beat
- roadmap: Make ML pre-processing and remote caching the 1.4.x flagships
- contributing: Keep temporary plans in docs/work, not dot-directories
- roadmap: Ship the whole plan in 1.4.0; 1.4.x patches are fixes and CFITSIO only
- work: Recommend obstore, both cache layouts and a loader-overhead target
- work: Keep the 1.4.0 release-notes draft with the plan
- io: Note the faster write paths in the 1.4.0 draft and architecture
- transforms: Batch/axis convention, missing-data table, accuracy
- data: Make the fits_collate_fn signature snippet valid Python
- work: Release-notes entries for small reads and the loader benchmark
- compat: Note streamed-write changes and record 1.4.0 plan decisions
- remote: Note the remote-cache hardening in the 1.4.0 behaviour changes
- release: Note flush errors and VLA descriptor reads for 1.4.0
- table: Note that compressed-table row windows decode whole tiles
- Document tile-compressed tables (read, write, CLI, architecture)
- compat: FITS format coverage table
- remote: Note small-file staging and prefetch numbers for 1.4.0
- cache: Decoded cache layouts, cache_layout= and the cache CLI
- compat: Note Q heap descriptors and VLA row views
- Describe the CFITSIO thread-safety patches and HCOMPRESS speedup
- remote: Add measured partial-read numbers to the 1.4.0 notes
- remote: Describe the round-trip savings of partial reads
- Describe parallel tile decode and encode
- remote: Say that remote reads walk headers only up to the HDU read
- remote: Document partial HTTP(S) reads and the range cache
- transforms: Say what RandomCutout does with a size larger than the image
- table: Document ZTABLE interop limits (PA in funpack, THEAP)
- cli: Side-by-side recipes for fpack, imcopy, fitscopy, ftools, STILTS
- compat: Document every default with its reason
- ml: Per-survey recipes for HST, JWST, Euclid, Rubin, Legacy, SDSS, DESI
- image: Unwritten image.writer pixels are stored 0, not zero
- release: Note ZTABLE size checks and the ZSIMPLE card position
- compat: Mark FITS time columns as supported (opt-in)
- api: List update_header in the return-types table
- cfitsio: Draft upstream reports for every torchfits-only CFITSIO fix
- Cookbook of the common FITS tasks, executed as a tour
- Release note for the torch-free CLI startup
- release: Final 1.4.0 release-notes draft and the 1.4.x patch policy
- compat: Scale limits for the out-of-core writers and remote reads
- compat: Generate the FITS format coverage table from its tests
- Performance guide, every claim tied to its measurement
- Migration guides for astropy, fitsio, CFITSIO and the FITS tools
- api: Document every exception, return type and CLI option spelling
- compat: Generate the time-columns coverage row with reader and schema
- release: File late 1.4.0 highlights under their sections, drop duplicates
- api: Correct read_batch_info and row_slice claims; add 1.4.0 quick paths
- roadmap: Describe what 1.4.0 delivers and the 1.4.x patch line
### Fixed
- table: A waiting writer is not starved by back-to-back readers
- typing: Mypy passes with and without obstore installed
- transforms: Background 3x3 median without torch.nanmedian
- header: update_header refuses a URL as not editable on any build
- write: Refuse BZIP2_1 up front on a build without bzip2
- cfitsio: A ZDITHER0 out of range never reads outside the dither table
- table: Boolean nulls refused by the native writers raise ValueError
- table: Name the real reason a boolean column with nulls is refused
- data: Multi-band EXTVER bands resolve from the decoded cache entry
- cli: Compress and decompress copy tables without reading them
- cli: Convert names a complex column as a usage error
- data: A missing HDU does not drop a valid decoded cache entry
- cli: Compress and decompress work on a local copy of a URL input
- cli: -F refuses wrapped inputs its output would misname
- cli: Per-part --progress lines for a multi-image compress
- cli: Compress -T measures what compress writes, and fails loudly
- cli: Decompress copies table HDUs byte for byte, as funpack does
- cli: Compress copies table HDUs byte for byte, as fpack does
- data: The fits table layout needs no raw copy of the source
- io: read(row_slice=) clips like table.read and refuses images
- data: The fits cache layout expands tile-compressed tables
- data: Derive a table's blocks entry in bounded memory
- data: Table cache entries that vanish or break fall back to the source
- stage: Call stage() progress callbacks on the calling thread; one lock and sidecar per file
- cli: -D treats every path as an input and never deletes after Ctrl-C
- cli: Apply setkey templates line by line, as CFITSIO does
- table: VOTable keeps null sub-arrays, string arrays, zones and text
- table: Boolean nulls only from booleans and nulls, in every shape
- cli: Compress -T expands tile-compressed table inputs
- data: Decode the predicate columns when a lazy blocks read falls back
- data: Blocks cache for tile-compressed tables without a decode
- table: Keep the rows after a null vector cell in VOTable output
- table: Refuse boolean nulls by name where no logical null fits
- table: Name the column for boolean nulls from pandas and column lists
- cli: Refuse -F/-D with --split hdu and an empty setkey template
- table: Write null array elements of VOTable cells as declared sentinels
- table: Keep the fixed TFORM for vector nulls in streaming writes
- io: Keep the failing path's own error in read_batch(strict=True)
- hdu: Slice numpy and tuple columns in TableHDU.iter_rows/head/filter
- **Breaking:** table: Decode string columns strictly, add decode_errors= opt-in
- table: Type schema(where=...) on a zero-row table
- cli: Drop or check BUNIT when arith/transform change the unit
- cli: Drop stale DATAMIN/DATAMAX in arith and cutout
- cli: Make 64-bit integer arith exact and saturating
- table: Accept a column dict in write_parquet/write_csv/write_ipc
- cli: Keep table layout and metadata on FITS-to-FITS convert
- cli: Publish every non-FITS and multi-step output atomically
- table: Name repeated TTYPE columns COL<i> on every read path
- native: Initialize CFITSIO's global lock when the core library loads
- data: Narrow the native table-read fallbacks
- data: Stream the rows of zero-column tables
- table: Store omitted columns' TNULL as-is in append/insert_rows
- native: Serialize table reads on a borrowed FITSFile handle
- data: Reject misaligned staged cutout bands and companions
- remote: Key prefetch state by destination and retire staged prefetches
- table: Range-check float payloads before row mutations write
- remote: Never cache a truncated HTTP body
- native: Publish image metadata only under the reader's generation
- table: Keep TTYPE-less columns through mutations
- native: Key shared read metadata by canonical path
- cli: Refuse hard-linked output aliases of the input
- table: Write Arrow IPC without the deprecated write_feather
- compress: Keep NaN pixels of quantized float images
- native: Lock the shared handle in TableReader(file_obj, hdu) reads
- io: Cache negative image-meta lookups
- transforms: Typed Payloads carry their own inverse statistics
- hdu: Table num_rows no longer turns header errors into 0 rows
- native: Type a zero-row VLA column from its schema TFORM
- cli: Strict JSON for complex and byte values in table preview
- cli: Let convert --columns/--where select from a table with complex columns
- table: Warn when a whole-table write clips a string to its schema width
- table: Wait out a concurrent read before a mutation's read-write open
- cli: Report VOSpace handle close failures in probe
- native: Close a partial CFITSIO handle when a write open fails
- cli: Explain truncated-file CFITSIO read errors
- cli: Exact arith for float operands on integer images; refuse NaN
- native: Stop a table write at the first failed column
- table: Narrow the rewrite temp cleanup and TFORM parse excepts
- table: Read a native width-1 scalar column as a scalar Arrow array
- cli: Report data-truncated files from verify as I/O errors
- cfitsio: Size the HCOMPRESS_1 tile buffer for full-range noise
- table: Release a failed read's descriptors without waiting for gc
- cli: Exit 2 for a missing -e HDU in cutout, convert and transform
- table: Refuse a zero-width vector column with a clear ValueError
- cli: Refuse vector columns in a CSV/TSV convert as a usage error
- table: Report a corrupt VLA table's real error from torchfits.read
- image: Say "compressed tile data is truncated or corrupt" on bad tiles
- cfitsio: Keep the in.fits(out.fits) copy request per thread
- core: Stop learning HDU offsets after a clock step or on FUSE/FAT
- io: Refuse writes through a closed native FITS handle
- io: Raise when the final flush of a written FITS file fails
- image: Refuse an image header that declares more data than the file
- io: Keep the declared shape of a zero-size tensor in a compressed write
- table: Keep MemoryError from an Arrow column conversion propagating
- io: Take a handle's file version from the descriptor it reads
- hdu: Stop pinning every unclosed HDUList and its file descriptor
- io: Tie learned HDU offsets to the exact file version they came from
- io: Refuse HCOMPRESS_1 default tiles smaller than 4x4 up front
- io: Refuse PLIO_1 pixels outside 0..2**24-1 before writing
- table: Write zero-row Arrow string columns instead of std::bad_cast
- io: Store a zero-size image HDU uncompressed instead of dying of SIGFPE
- table: Name a non-numeric TSCAL/TZERO card instead of a bare float() error
- metadata: Drop stray bytes from TTYPE/TFORM in read_colnames and read_table_info
- checksum: Refuse an HDU whose declared data runs past the end of file
- table: Accept zero-row N-D cell blocks in row mutations
- table: Write a zero-row character column instead of std::bad_cast
- cfitsio: Stop the RICE_1 decoders reading past a corrupt tile
- data: Let make_loader(batch_size=None) pass samples through
- data: Raise HDUNotFoundError from an eager FitsTableDataset
- cache: Close cached table readers on clear_all_caches
- cfitsio: Bound the HCOMPRESS encoder's writes by its tile buffer
- cli: Bound torchfits stats memory to about twice the image
- table: Size the where= match index by matches, not by the window
- hdu: Report a compressed image's own shape and dtype
- where: Treat IN literals outside a numeric column's range as non-matches
- where: Keep byte vector columns numeric in the torch-mask filter
- table: Lay out an equal-length VLA first batch as VLA in table.writer
- table: Type identity-scaled TNULL columns as float64 in schema()
- table: Stream identity-scaled TNULL columns through the buffered reader
- native: Pin TableReader raw reads to one descriptor opened at construction
- io: Keep Inf and -0.0 in lossless tiles of ZBLANK float images
- io: Key cached reads by the version of the file they were read from
- native: Tie cached image metadata to the descriptor's file version
- write: Keep header cards from contradicting int8, float and ASCII data
- transforms: Sample a sparse group's valid pixels, not NaN
- data: Resolve a file edited in place to a remote URL
- data: Make the lazily gathered table batch a real sequence
- io: Never swap a directory or special file in an atomic publish
- transforms: Trace under torch.compile without graph breaks
- transforms: No host-to-device copies of constants per call
- transforms: Header transforms honour masks on bare tensors, no read-back
- transforms: Keep float16/bfloat16 results in the input dtype
- data: Keep the per-file check when resolving verified cache entries
- table: Never serve a stale decoded compressed table; clean up in workers
- table: Write decoded table tiles with pwrite, not a shared mapping
- image: Check tile-read band handles against the opened version
- cache: Cross-check a blocks entry's geometry before allocating
- remote: Retry transient failures of partial reads with typed errors
- table: Lock the read_torch(where=) plan cache
- table: Cap the decoded size of VLA rows by the heap they share
- cfitsio: Release memory-driver slots under the CFITSIO lock
- remote: Give forked workers fresh range-cache and HDU-index locks
- table: Widen P descriptors to Q on a temp copy, not in place
- remote: Resolve pool hosts outside the connection-pool registry lock
- cache: Bound cache-lock waits and drop locks inherited by forked children
- cfitsio: Report write errors from the buffer flush
- cache: Let small-object prefetches fill the shared tier first
- remote: Read 'P' heap descriptors as unsigned in partial table reads
- cache: Keep content-selecting query parameters in remote cache keys
- cache: Degrade to lock-free fetches where the filesystem has no flock
- hdu: Write the spliced XTENSION card in fixed format
- remote: Enforce offline mode on pooled range requests
- remote: Refuse partial reads that cannot pin the object version
- remote: Redact signed URLs in partial-read errors and logs
- cache: Refuse planted range-cache indexes and symlinks in cache dirs
- remote: Never record range-cache bytes written into an evicted file
- remote: Never serve holes after another process re-creates a range-cache entry
- table: Read 'P' VLA descriptors as unsigned 32-bit fields
- remote: Allow ten consecutive fill-race refusals per batch
- remote: Retry handle reads of a range-cache file filled under them
- data: Reset the prefetch pool guard in forked workers
- remote: Write prefetched bytes before a read's ensure reports them cached
- cache: Decoded entries of staged local files match in-place reads
- cache: Reset in-process entry locks in forked children
- cfitsio: Publish CFITSIO's first-use globals with atomics
- cfitsio: Remove two data races in CFITSIO locking
- remote: Keep scan prefetch from invalidating the open native reader
- http: Keep signed-URL secrets out of guard and range-read errors
- remote: Reopen the range-cache data file after its entry is reset
- io: Write_subset refuses a truncated data unit before writing
- table: Read fpack ZTABLE output whose heap sits at an uncounted THEAP
- typing: Give public reads their real return types for strict users
- table: Warn when a stream's first batch fixes a degenerate quantize scale
- cli: Compress keeps checksums like fpack; refuse stray --table-rows
- image: Refuse bool section starts in image.writer and write_subset
- table: Read_table_info names a compressed table's missing ZFORMn
- table: Read ZTABLE P descriptors unsigned
- cli: Decompress drops fpack's default EXTNAME 'COMPRESSED_IMAGE'
- table: Never unlink a decoded ZTABLE copy another read was just given
- cli: Name compress/decompress --out-dir outputs like fpack/funpack
- table: No file-size cap on ZTABLE reads of bzip2/compress files
- cli: Write ZSIMPLE where funpack expects it
- table: Automatic TNULL for uint64 columns in table.writer()
- io: Refuse 2**63 in write_subset to 64-bit integer images
- table: Bound ZTABLE decode allocations by the compressed bytes
- data: Give a prefetcher transform the payload of a list batch
- cfitsio: Fail a table header whose NAXIS1/NAXIS2 is not an integer
- io: Name unknown URL schemes, refuse bad keywords, write big-endian arrays
- Write TensorHDU(header=...) without data as a header-only HDU
- table: Stream variable-length string columns without crashing
- cfitsio: Refuse compressed images with no tiles along an axis
- compress: Refuse HCOMPRESS tile shapes that leave a short last tile
- remote: Read URL lists partially and open object-store URLs
- cache: Send one request for a prefetch that fails permanently
- write: Refuse PLIO_1 float images with ValueError
- cli: Make cache stage progress opt-in with --progress
- table: Keep table.writer()'s documented attributes after close
- data: Accept an EXTNAME in lazy FitsTableDataset; type hdu as int | str
- typing: Expose write_subset to type checkers
- data: Make Band's planes keyword-only, as documented
- image: Name ImageWriter.write's box origin start=, like write_subset
### Performance
- io: One lock per descriptor in the Windows positional-I/O emulation
- table: Encode boolean nulls once, with Arrow compute
- cli: Expand a compressed input once for compress -T
- table: Format VOTable numeric and boolean columns a column at a time
- data: Fetch multiband raw files only when needed; defer table window reads
- image: Convert int_to_float bands without rebuilding the header
- write: Skip the realpath walk and cache stats for a new file
- cli: Import only the module of the command that runs
- remote: Fetch only the needed tiles of a remote tile-compressed table
- native: Release the GIL while deleting table rows
- cli: Stream convert --columns/--where for non-FITS output
- native: Release the GIL in the table write and mutation bindings
- cli: Stream convert --to fits through table.writer
- data: Read each FitsTableIterableDataset where= chunk once

- table: Read the stream_table header at most once
- io: Cache the host tensor in the fallback image read
- io: Move large batch tensors to the device one by one
- transforms: FITSHeaderScale validates the payload state once
- cli: Walk remote HDU headers once for an HTTP box cutout
- data: Read FitsTableDataset where= rows in a single pass
- native: Tiled parallel pread for buffered table projections
- table: Evaluate read_torch(where=) one row window at a time
- io: Write images and HDU lists without holding the GIL
- io: Open FITS handles and table readers without the GIL
- io: Release the GIL while writing and verifying checksums
- io: Reuse learned HDU offsets so reading HDU n is O(1)
- hdu: List a many-HDU file through one open handle
- native: Specialized column gathers and one output block for table reads
- native: Make the first read of a name cheap again
- native: Keep the byte-swap copy loops tight and out of line
- native: Move a re-read path to the front of the raw-fd LRU in O(1)
- table: Trim blank-padded string columns in Arrow, not numpy
- table: Stop rebuilding full column metadata in per-read schema passes
- native: Read the HDU-offset file version at close, not on every open
- native: Remember path resolution for the metadata validation window
- io: Store unsigned columns and compressed images by a sign-bit flip
- table: Row-pack stream batches and appends that write every column
- table: Row-packed table writes, numpy strings as bytes, cards and checksums in one handle
- io: Drop the mkstemp round trip and the second realpath per write
- native: Write image data big-endian in 1 MiB chunks, cards and checksums in one handle
- transforms: Mask_from_nan in two elementwise passes
- io: Publish overwrites by swapping names, not renaming over
- data: Skip per-item remote checks when every dataset file is local
- transforms: Fewer full-frame passes in SigmaClip and validity masks
- io: Plan repeated use_cache=False image reads too
- transforms: Sampled, sync-free robust statistics and vectorised mesh
- data: Gather FitsTableDataset batches per column in __getitems__
- data: Read an item's flux and companion HDUs in one call
- io: Plan repeated EXTNAME and multi-HDU image reads too
- io: Replay a resolved plan for repeated small image reads
- data: Test the vos prefix before scanning the path for whitespace
- remote: Cheaper cold header reads: pooled first request, small probe
- image: Bound the encoded tiles a parallel tile write holds
- data: Resolve warm remote items without a stat per file
- data: Cut per-item overhead of warm remote epochs
- data: Prefetch small remote files on a shared pool with one committer
- stage: Fetch small objects ahead, promote them on one thread
- stage: Copy small filesystem files through memory, large ones side by side
- cache: Trim per-entry bookkeeping of a fetch
- data: Stack batches straight into pinned memory without workers
- cache: Two-stat warm path for decoded cache reads
- table: Reuse the read_torch(where=) plan per file version
- remote: Fetch whole HTTP files over pinned keep-alive connections
- table: Run read_torch(where=) through the native windowed scan
- table: Decode VLA heaps in bulk instead of per row
- cfitsio: Make the HCOMPRESS coder reentrant
- remote: ACK ranged responses at once on keep-alive connections
- remote: Cheaper per-object bookkeeping for small object-store fetches
- remote: Sync fetched files only on TORCHFITS_FSYNC and reuse copy buffers
- remote: Fewer round trips and less per-file overhead when staging
- remote: Fetch an extension's data with its header on whole-HDU reads
- remote: Stream a whole-HDU read from the opening request
- remote: Walk remote headers only as far as the requested HDU
- remote: Serve warm partial reads without requests or index reads
- io: Decode and encode compressed image tiles in parallel
- data: Cut image dataset per-item overhead on a warm epoch
- table: Read only the needed tiles' VLA heap ranges of a ZTABLE
- remote: Coalesce the rows of a wide-image cutout into one request
- cli: Run pixel-moving commands without importing torch
- write: Prune collected HDUList entries from the open-file registry
- write: Skip path resolution in cache invalidation when nothing is open
- cli: Open an image section once in torchfits cutout
- cli: Keep the HTTP stack out of CLI startup and local commands
### Added
- cli: --progress for serially coded images and for each -J input
- data: Table blocks entries serve without the source's copy
- io: Portable positional file I/O for Windows; manual Windows lane
- cli: Report tiles and bytes inside one long compress or verify
- data: Blocks cache layout for tables; cache_layout= on the table datasets
- table: Write boolean nulls as FITS logical nulls
- api: Make StageProgress a subclass of torchfits.Progress
- table: Write VOTable 1.4 from table.write_votable and torchfits convert
- cli: Apply fthedit-style template files with setkey --template
- cli: Add fpack -T/-F/-D equivalents to compress and decompress
- data: Accept row_slice= in read() and the table datasets
- data: Accept cache_layout= in FitsMultiBandDataset
- image: Accept int_to_float= in image.writer (fpack -i2f parity with write)
- table: Type time_columns= as bool | str | Sequence[str]
- table: Export the TableWriter type both table.writer() variants share
- api: Export OfflineError, CacheFullError and IntegrityError at the root
- Compress integer images as quantized floats (fpack -i2f)
- compress: Explicit float quantization and dither controls
- compress: Tile geometry for tile-compressed image writes
- table: Native, torch-free, windowed where= filtering
- table: Stream batches into FITS tables with table.writer()
- table: Read and write TDIM-shaped N-D table cells
- data: Lazy block-cached mode for FitsTableDataset
- table: Accept decode_errors= in the interop converters
- table: Raise UnknownColumnError for an unknown column name
- io: Tile-compression options on write_tensor/insert_hdu/replace_hdu
- table: Raise ColumnExistsError for a column name already in use
- io: Opt-in durable publishes and reclaim crashed writers' temp files
- transforms: Rgb() takes (B, C, H, W) batches
- examples: "GPU never idle" training-loop benchmark
- data: Device prefetch, padded and bucketed batches, seeded make_loader
- remote: Read s3/gs/az URLs partially and VOSpace URLs through the cache
- table: Keep fixed TFORM for vector and N-D Arrow cells with nulls
- data: Serve tile-compressed tables in FitsTableDataset
- table: Shaped string arrays (TDIM on A columns) read and write
- cli: Compress and decompress tables; read ZTABLE in info/table/convert
- table: Append, quantize and automatic TNULL in table.writer()
- table: Read and write tile-compressed tables (ZTABLE)
- io: Update image sections in place with write_subset()
- header: LONGSTRN, CONTINUE comments and padding-safe in-place edits
- image: Stream images larger than memory with image.writer()
- io: Read random groups (UVFITS) primary HDUs
- header: Opt-in INHERIT convention for extension headers
- table: Read legacy A3DTABLE extensions as binary tables
- cache: Decoded cache layouts "fits" and "blocks" (RC-4)
- table: Write 64-bit Q heap descriptors past 2 GiB
- remote: Stage() returns the list of local paths and expands directories
- remote: Concurrent prefetch window, remote cache counters, private-host opt-in
- remote: Read only the needed bytes of remote images and tables
- cli: Let -j set the tile compression threads
- cache: Budgeted tiered cache, torchfits.stage() and `torchfits cache`
- remote: One Source interface for HTTP, VOSpace, filesystems and object stores
- remote: Walk remote FITS headers by Range requests
- remote: Add an on-disk byte-range cache for partial HTTP reads
- cache: Misses, time to first byte and per-source throughput in get_cache_stats
- io: Add progress callbacks and --progress, cancel without partial output
- hdu: Print headers as cards and show compression in HDU reprs
- data: Multi-band, multi-HDU samples by EXTNAME/EXTVER
- cli: Table -c/--columns selects preview columns
- errors: Name the file, HDU, column or keyword in every user error
- cli: Verify walks .gz/.bz2/remote files; add verify --strict
- transforms: Astronomy-aware batched augmentation
- cli: Setkey --checksum writes CHECKSUM/DATASUM
- cli: Copy -e extracts HDUs; refuse [...] filters on copy
- cli: Diff --ignore-keyword, --ignore-comment, --rtol/--atol
- cli: Convert --row-slice and several input tables
- Write random groups (GROUPS = T) primary HDUs
- table: List the members of a FITS grouping table
- table: Read FITS time columns as Arrow timestamps (time_columns=)
- io: Update_header edits header keywords in place
- table: Accept row_slice= in table.read_torch
- errors: Add torchfits.TorchFitsError as a common exception base
- cli: Add --ignore-hdus and --ignore-fields to torchfits diff
- table: Accept time_columns= in table.reader and table.schema

## [1.3.3] — 2026-11-20

Final release of 1.3.3rc1, with no code changes. The full wheel matrix was
built and validated from the candidate:
- Linux x86_64 and aarch64, and macOS arm64;
- one `cp311` wheel and one `cp312-abi3` wheel per platform.

The candidate wheel was installed and smoke-tested on PyTorch 2.12.1 and
2.15.0. See **1.3.3rc1** below for the highlights and behaviour changes: the
native extension no longer links libtorch, and one wheel serves `torch>=2.12`.

## [1.3.3rc1] — 2026-11-20

### Highlights
The native extension no longer links libtorch. It decodes into its own
buffers and hands each result to PyTorch through DLPack (zero copy, public
Python API only), and it is built against the CPython stable ABI. One wheel per
platform (`cp312-abi3`, plus `cp311`) now works with **PyTorch 2.12 and every
later release** (`torch>=2.12`, no upper bound) instead of one torchfits
release per PyTorch minor. Dtypes, zero-copy behaviour, scaling, string,
variable-length and NULL handling are unchanged.

### Behaviour changes
- **PyTorch range.** The runtime requirement is `torch>=2.12` (was
  `>=2.14,<2.15`). CI tests the floor and the newest release (2.15);
  `scripts/torch_support.json` records both.
- **No `[cpu]` / `[cuda]` extras.** They pinned one PyTorch minor's build
  flavour. Install the PyTorch build you want first
  (`pip install torch --index-url https://download.pytorch.org/whl/cpu`, or a
  `cuXXX` index), then `pip install torchfits`.
- **No import-time PyTorch version check.** `import torchfits._C` loads no
  libtorch and no longer raises "built for PyTorch X.Y"; the first tensor result
  imports `torch.utils.dlpack`.
- **Threads.** Native table decoding runs on torchfits's own pool, sized by
  `TORCHFITS_NUM_THREADS`, instead of PyTorch's intra-op pool, so
  `torch.set_num_threads` no longer limits it.
- **Building from source needs no PyTorch.**

### Changed
- **Breaking:** native: Link no libtorch; one abi3 wheel serves torch>=2.12

### Fixed
- data: Select where= rows by advanced indexing, not index_select
  (torch before 2.14 has no `index_select` for uint16/uint32/uint64, so
  `where=` on a table dataset with an unsigned column fell back to the Arrow
  representation)

### Performance
- core: Let the caller claim parallel_for chunks; idle workers spin briefly
  (buffered table reads of 50k-100k rows are 20-40% faster than 1.3.2 on an
  8-core arm64 Mac; 2k-10k-row windows and image reads are within ~5%). Each
  returned tensor costs about 0.3-0.6 us more to hand over (DLPack import
  instead of a libtorch wrap), visible only on many tiny reads: a 64x64 cutout
  +0.3 us (+20-30%), a 100-column 1k-row table +60 us (+15-25%).

### Docs
- backlog: Drop r7c-22, commentary replay is fixed in 1.3.2

## [1.3.2] — 2026-11-03

Final release of 1.3.2rc1 with no code changes: the full wheel matrix
(Linux x86_64/aarch64 for Python 3.11–3.15, macOS arm64 for 3.11–3.14) was
built and validated from the candidate. See **1.3.2rc1** below for the
highlights, behaviour changes, security fixes and the complete list.

## [1.3.2rc1] — 2026-11-03

### Highlights
A correctness and safety release from a full audit of the library. Many
fixes change results that were silently wrong in 1.3.1 (BIT columns, `where=`
on integer and NULL columns, uint64 and int8 data, scaled-column edits, stale
handles after a file replace), close four ways around the remote-URL SSRF
guard, and make every write atomic. Read **Behaviour changes** before
upgrading.

### Behaviour changes
- **Exceptions.** A missing HDU (unknown EXTNAME, out-of-range or negative
  index) raises `torchfits.HDUNotFoundError` on every route; it is also a
  `KeyError`, `IndexError`, `ValueError` and `RuntimeError`, so existing
  `except` clauses keep working. A missing local file raises
  `FileNotFoundError` (also a `RuntimeError`) on every route. `write()` raises
  `ValueError` / `TypeError` for bad arguments instead of wrapping them in
  `RuntimeError`. `read_extname` raises for a missing file or HDU (it still
  returns `None` when the HDU has no EXTNAME); `read_batch(strict=False)` keeps
  those two error types.
- **TNULL** is compared with the raw stored value (FITS standard), and
  torchfits now writes it that way. Files written by 1.3.1 with a value-domain
  unsigned TNULL still read their nulls.
- **uint64 and int8.** uint64 images and columns (BZERO/TZERO = 2**63) read as
  `torch.uint64` instead of float64 and can be written. int8 table columns are
  written with TZERO = -128 and read back as int8 (1.3.1 stored them as uint8).
- **`where=`:** `IS NULL` also matches NaN; `== NULL` / `!= NULL` on numeric
  columns raise; quoted literals are taken literally (only `''` escapes);
  predicates on vector columns raise on every backend.
- **Refused operations** (they used to corrupt or silently misbehave):
  - HDU edits that would renumber other HDUs, edits on a read-only file, and
    `delete_hdu(..., compress=...)`;
  - `update_rows` with out-of-range integers, non-ASCII strings in table
    mutations, `delete_rows(path, None)`;
  - a leading `!` or a CFITSIO `[...]` / `(...)` section in a write path;
  - tile compression of 64-bit integer images;
  - remote URLs containing `@`, non-canonical numeric hosts, non-global
    addresses, and redirects to another host.
- **HDU edits** (`insert_hdu`, `replace_hdu`, `delete_hdu`) copy untouched
  HDUs byte for byte, so they keep their tile compression and scaled storage;
  `compress=` applies only to the HDU being written.
- **Table datasets** return the same torch-native values with and without
  `where=` (nulls as stored sentinels; use `TNullToNan`).
- **`replace_column`** takes physical values on scaled or unsigned columns,
  and an unsigned dtype without `format=` replaces the column layout.
- **Transforms:** `rgb()` returns float32; `MeshBackgroundSubtract` now really
  sigma-clips each tile with `n_sigma` / `max_iter` (`max_iter=0` restores the
  plain tile median).
- **CLI:** `diff` compares pixels and table rows exactly (exit 0 means
  identical data); `stats` skips NaN/BLANK pixels, reports them as `nbad`,
  uses float64 and a midpoint median, and gives exact integer min/max for
  integer images; `convert` to PNG puts pixel (1,1) bottom-left by default
  (`--origin upper` for the 1.3.1 orientation); `setkey` refuses structural
  keywords and refreshes existing checksums; `cutout --box` shifts CRPIX.
- **`clear_cache(disk=True)`** removes the cache root and only torchfits'
  own download files from a `TORCHFITS_REMOTE_CACHE` directory set outside it.

### Security
- The remote-URL guard covers every CFITSIO network driver and refuses
  non-canonical numeric hosts (e.g. `0177.0.0.1`), non-global addresses
  (including CGNAT) and `@` anywhere in the URL. Patched CFITSIO no longer
  follows redirects to another host, honours `@` only in the authority, and
  no longer reports uninitialised memory in HTTP errors.

### Added
- io: Read and write uint64 with the FITS BZERO/TZERO = 2**63 convention
- io: Accept an EXTNAME in write_checksums and verify_checksums
- data: Add return_label= to the image, cube, tensor and table datasets
- data: Accept labels= and label_key= on the image and cube iterable datasets
- io: Add HDUNotFoundError for unknown or out-of-range HDUs
### Fixed
- http: Block IANA special-purpose ranges on every Python version
- io: Serve Python-fetched https cutouts on builds without libcurl
- table: Allow update_rows/append_rows on unsigned columns
- table: Gather complex columns at full width in filtered mmap reads
- table: Convert VLA row payloads to the column type on append/update
- io: Validate every HDU header before the native writers create a file
- table: Skip caller cards that would rewrite a written table's layout
- table: Read an ASCII schema 'Aw' width after the code letter
- io: Refuse non-CPU arrays in native image and table writes
- table: Refuse a foreign capsule as an mmap TableReader
- table: Stop reading stride(0) of a 0-d BIT or byte-string payload
- table: Flush a borrowed handle before reading a table through it
- io: Stop handles opened before a file replace using the new file's metadata
- table: Read 'PA' VLA columns as bytes and reject 'PC'/'PM'/'PX'
- table: Write rAw sub-string columns one row per value
- table: Validate the whole rename_columns mapping before writing TTYPEn
- io: Keep FITSFile handles safe across get_num_hdus, table reads and close
- io: Reset the compression quantize level for every HDU
- table: Stop truncating float literals in integer-column pushdown filters
- table: Read BIT columns row by row when the repeat is not byte-aligned
- stats: Promote float32 to float64 for quantiles over > 2**24 elements
- build: Apply NIOBUF/MINDIRECT to every target via a vendored-header patch
- build: Require the core to define every CFITSIO symbol _C imports on ELF
- build: Ship the bzip2 license with wheels that bundle libbz2
- build: Drop the dead CFITSIO_HAVE_SSSE3 define and document SSSE3
- build: Clear a cached USE_BZIP2 when TORCHFITS_USE_BZIP2 is OFF
- core: Bound the shared per-path metadata registry
- core: Keep started pool workers when a worker thread cannot start
- core: Create the core thread pool once under concurrent first use
- core: Re-validate extended-syntax paths and stop caching URLs
- core: Publish path-level probe answers only for the current generation
- core: Type read_keys values the way read_header does
- table: Reject a schema bit repeat that disagrees with the payload width
- build: Size BZIP2 float tiles correctly and reject short bzip2 tiles
- build: Keep the vendored CFITSIO tree when vendor.sh fails
- io: Compress uint16 images with PLIO_1
- io: Refuse HDU edits that would renumber the other HDUs
- io: Keep untouched scaled images' stored codes across HDU edits
- cache: Clear overridden remote and sample roots with clear_cache(disk=True)
- io: Take the read-cache file signature before reading
- io: Invalidate path caches after write_checksums
- io: Write numpy images with negative strides
- io: Match EXTNAME case-insensitively in replace_hdu and delete_hdu
- io: Stop rewrites from stacking CFITSIO's standard COMMENT block
- io: Keep x.fits.gz gzip-compressed on overwrite and HDU edits
- io: Drop BSCALE/BZERO copied onto an integer tensor of another BITPIX
- io: Let write() raise the documented ValueError for invalid input
- io: Reject CFITSIO's '!' clobber prefix in write paths
- io: Never clobber or delete a file that appears during overwrite=False
- io: Keep a source TFORM on rewrite only for the same column layout
- table: Write and read int8 columns with the signed-byte convention
- table: Write uint64 TZERO = 2**63 exactly on every path
- io: Honor mode= and EXTNAMEs on every read route
- io: Refuse HTTP range cutouts of table HDUs
- io: Validate cached reads of file.fits[N] and file:// paths against the file
- where: Take string literals literally and align read_torch literals
- table: Key cached native table readers by the resolved path
- hdu: Resolve TableHDURef column-file edits against the file's columns
- hdu: Renumber column cards when TableHDU.to_fits writes a subset
- table: Carry typed header cards through insert/replace_column
- table: Re-stamp CHECKSUM/DATASUM after row and column edits
- where: Refuse vector-column predicates on every backend
- where: Resolve cpp-backend string predicates with the caller's decoding
- table: Check ASCII and width for strings in every row mutation
- table: Write None in string columns as a blank value
- table: Reject delete_rows(path, None) instead of deleting every row
- table: Compare TNULL with the stored value before TSCAL/TZERO
- table: Refuse out-of-range integers in update_rows before writing
- table: Keep scaled columns' stored values across insert/replace_column
- where: Compare integer columns exactly against float and wide literals
- where: Keep NULL OR TRUE rows with Kleene and/or
- table: Write signed payloads into uint64 columns as physical values
- table: Infer ASCII TFORMs for column edits on ASCII tables
- table: Write 0-row numpy string columns with their dtype width
- hdu: Give refreshed TableHDURef views typed header cards
- where: Read quoted literals literally in the public parse helpers
- hdu: Keep untouched HDUs byte-identical across insert/replace/delete
- table: Size numpy string columns from their dtype width
- table: Read scaled cells of gzip tables from the decompressed stream
- io: Write None, complex and big-int header values read_header returns
- header: Keep orphan CONTINUE cards off earlier string values
- hdu: Report the DataView dtype with the native reader's exact rule
- hdu: Look up HDUList names like CFITSIO and support "in"
- hdu: Keep Header.copy, | and |= on the card list
- hdu: Rebuild Header from its cards under pickle and copy
- http: Connect to the configured proxy instead of the pinned target
- data: Never cache a non-FITS HTTP body as a download
- http: Guard every CFITSIO network driver scheme
- io: Report missing libcurl and CFITSIO's reason on open failures
- http: Stop CFITSIO following redirects to unguarded hosts
- http: Refuse non-canonical numeric hosts and non-global addresses
- scripts: No --user cibuildwheel install; fail CFHT fetch on missing frames
- release: Refuse Unreleased notes for a final release
- scripts: Make ci-local build first and run mypy, changelog-check, full tests
- scripts: Never pick a pre-release tag for the stable docs root
- scripts: Count launcher failures in the CANFAR CUDA verify summary
- scripts: Report failing wheel build/verify cells as FAIL
- scripts: Parse breaking and revert subjects; reject non-conventional ones
- data: Collate nested per-arm dicts in fits_collate_fn
- data: Keep table dataset rows torch-native under where=
- transforms: Broadcast spatial masks in weighted stats and IRAF zscale
- transforms: Ignore empty tiles in the mesh background 3x3 filter
- transforms: Run IRAF zscale on MPS in float32
- transforms: Keep NaN/masked pixels out of the IRAF zscale fit
- cli: Decompress restores a compressed primary image as the primary
- cli: Setkey coerces only plain numeric literals
- cli: Convert reports bad --columns/--where as usage errors
- cli: Cutout --box shifts CRPIX to the cutout origin
- cli: Arith keeps huge integral scalars as floats
- cli: Arith output dtype no longer follows a float64 operand B
- cli: Arith stacks HDUs only when their dtypes match
- cli: Setkey validates before copying to -o/--out-dir
- cli: Setkey refreshes CHECKSUM/DATASUM in edited HDUs that had them
- cli: Setkey refuses structural and tile-compression keywords
- cli: Setkey --delete/--rename find HIERARCH keywords
- cli: Report compressed image shapes row-major like uncompressed ones
- cli: Cutout checks compressed image size and refuses -e with a section
- cli: Stats over finite pixels in float64 with midpoint median
- cli: Diff compares pixels and table rows exactly
- transforms: Compose accepts plain callables
- hdu: TableHDURef reads its header lazily and validates every window
- table: Keep where= reads torch-free unless torch is already imported
- transforms: Sigma-clip mesh background tiles with n_sigma and max_iter
- table: Accept pathlib.Path in table.write cache invalidation
- io: Let remote cutouts of tile-compressed HDUs fall back to a download
- io: Create and open paths with '[' in a directory literally
- io: Raise argument errors from open(mode=) and table.read(hdu<0) as is
- io: Keep delete_hdu torch-free and correct the torch-free table
- hdu: Refuse insert/replace/delete_hdu on a read-only file
- hdu: Splice HDUs in files with trailing bytes after the last HDU
- write: Skip an empty in-memory primary when writing a compressed MEF
- hdu: Route HDUList.write through torchfits.write's path contract
- io: Raise a readable open error when CFITSIO's error stack holds raw bytes
- http: Refuse '@' in CFITSIO URLs and parse userinfo only in the authority
- io: Let write() raise argument TypeErrors unchanged
- table: Infer the TZERO convention for unsigned and int8 in insert_column
- table: Raise ValueError naming TNULL/TSCAL/TZERO for bad schema numerics
- table: Return typed empty columns for 0-row tables and num_rows=0
- io: Write the uint64 BZERO/TZERO offset as the exact integer 2**63
- table: Let replace_column adopt the layout of unsigned and int8 values
- io: Reject tile compression of 64-bit integer images up front
- io: Raise FileNotFoundError for a missing local file on every route
- cli: Report an out-of-range -e with the library's HDU message
- io: Raise HDUNotFoundError from table, HDU-edit and HDUList lookups
- table: Compare where= literals beyond int64 exactly in the native scan
- build: Stop the ELF link gate reading libc fflush/ffs* as CFITSIO
- write: Keep the empty primary's header cards on a compressed MEF
- io: Reject CFITSIO [..]/(..) sections on write paths
- io: Flush a write handle on close() while a TableReader borrows it
- table: Replace_column takes physical values on a scaled column
- table: Accept a uint64 tnull at or above 2**63
- table: Read 1.3.1 value-domain unsigned TNULL as a null
- errors: Keep except RuntimeError catching missing HDUs and files
- cache: Never delete user-configured cache override directories
- build: Stop the ELF link gate reading mangled C++ names as CFITSIO
### Performance
- png: Export PNG scanlines in one copy instead of per-element Python loop
- rgb: Float32 display path, in-place prep, subsampled p90; convert --origin

- io: Read a missing EXTNAME without an exception or lookup re-check
- io: Answer .fits.gz metadata from one decompression per file
- table: Read dense rows= selections through merged block reads
- io: Read EXTNAME/HDUNAME in one missing_ok call in the name scan
- io: Cache explicit mode= reads under a mode-keyed entry
### Docs
- Say the real-CFHT suites never run in CI and list both files
- Correct AGENTS.md claims about test markers, changelog-check, stubs
- examples: Say the cutout command now shifts CRPIX
- cli: Document convert --origin; align docs contract with CRPIX shift
- contributing: Make the torch-boundary audit recipe run
- architecture: Correct dtype map, image mmap ownership and env var list
- index: Say device= copies a host-decoded tensor, not native GPU decode
- examples-ml: Correct dataset output table, bash continuations and numbering
- api-transforms: Match signatures, rgb dtypes and weighted support to code
- api-data: Match zeropoint and rank lookup order to the code
- api-tables: To_duckdb returns a relation, not a connection
- install: Mark the bzip2/libcurl build flags as a diagnostic
- api-core-io: Correct read_batch_info, compression losslessness and errors
- api: Name Header.cards instead of a nonexistent read_header_cards
- io: Note that PLIO_1 uint16 images read 32768 off in astropy
- io: Document HDUNotFoundError and FileNotFoundError for lookups

## [1.3.1] — 2026-10-26

### Changed
- Make `torchfits.read` fully discoverable with explicit keyword-only options
  and remove ineffective cache-policy objects, ignored tuning arguments, and
  private compatibility exports.
- Make every CLI command self-describing, add root `--version`, register the
  supported transforms explicitly, and reject inapplicable or conflicting
  options before touching output files.

### Fixed
- Reject overflowing, truncated, or out-of-bounds binary, ASCII, and
  variable-length table geometry before allocation or I/O while preserving
  valid empty tables.
- Preserve every normalized option in multi-file reads and keep explicit mode,
  cache, scaling, dtype, row-window, and device behavior consistent across
  single-file and batch paths.
- Keep compression lossless by default, validate codec/dtype combinations,
  compare repeated header cards in order, complete multi-block remote headers,
  enforce probe deadlines, and prevent case or Unicode-equivalent output
  collisions.
- Build self-contained source archives and validate the exact wheel matrix,
  metadata, licenses, native linkage, macOS deployment floor, release-candidate
  provenance, archive safety, and artifact digests before publication.

### Performance
- Avoid redundant floating-point NaN masks and unnecessary table-read dispatch
  work without benchmark-specific routing or sampling heuristics.

### Documentation
- Synchronize the public API, CLI recipes, examples, supported Python/PyTorch
  lane, platform requirements, and guarded release procedure with the shipped
  implementation.

## [1.3.1rc3] — 2026-10-26

### Fixed
- Accept auditwheel's compound manylinux tags when they include the required
  manylinux 2.28 tag plus a compatible lower glibc floor for the same
  architecture.

## [1.3.1rc2] — 2026-10-26

### Removed
- Remove ineffective cache-policy configuration, private re-export shims,
  implementation-only exports, ignored loader tuning arguments, and ignored
  native image-write parameters instead of preserving no-op compatibility
  surfaces.
- Replace the hidden `read(options=...)` object and catch-all keyword surface
  with explicit, discoverable keyword-only read options.

### Fixed
- Reject overflowing or out-of-bounds binary, ASCII, and variable-length table
  geometry before allocation or I/O while preserving valid empty binary tables.
- Preserve every normalized read option across multi-file reads and prevent a
  top-level mode default from overriding an explicitly selected mode.
- Make every CLI option self-describing and enforce option applicability,
  destination collision checks, transform registration, lossless compression
  defaults, complete remote headers, ordered duplicate header cards, stdin-only
  `setkey`, and root version reporting.
- Require an exact release-candidate source tree, validate the complete wheel
  matrix and native platform floor, ship self-contained source archives, and
  require explicit approval before stable PyPI and GitHub publication.

### Performance
- Avoid redundant floating-point NaN masks for comparisons whose IEEE result
  already excludes NaNs, and remove redundant table-read dispatch work.

### Docs
- home: Focus the home page on arrays, tables, and cutouts
- roadmap: Drop the out-of-scope list
- Synchronize the public API, CLI, platform requirements, examples, and release
  procedure with the 1.3.1 implementation.

## [1.3.1rc1] — 2026-10-24

### Fixed
- Correct the cache docs and enforce the rc gate
  `clear_file_cache` is documented for what it actually clears, the cache
  policy is expanded in one place, `TableHDU.select` keeps its source path,
  and the wheel workflow refuses a stable tag with no `vX.Y.Zrc*` tag.
- Drop the stale handles flag and pin TableHDU header to keyword
  `cache_subsystem_policy()` no longer reports the removed `handles` flag, so
  `clear_file_cache(**cache_subsystem_policy("all"))` works again. `TableHDU`
  takes `header`, `source_path` and `source_hdu` as keyword-only, so a
  positional header can no longer bind as `source_path` and drop the header
  cards on write.

- release: Build the sdist without installing torch
  The sdist job no longer installs the torch wheel. An isolated build pulled
  that 2 GB wheel, filled the runner disk, and left the tag without an sdist.
- release: Map wheel tags with portable sed
  Wheel filenames are parsed with a sed expression that works on both GNU and
  BSD sed, so macOS can map a wheel back to its Python tag.
- release: Skip the build dependency check for the sdist
  `--no-isolation` still checks build requirements, so the sdist build passes
  `--skip-dependency-check` and does not require torch.
### Docs
- release: Require an rc tag before every stable release
  `scripts/check_release_rc.py` runs before PyPI upload and refuses a stable
  tag with no matching `vX.Y.Zrc*` tag.

### Added
- build: Add an opt-in instrumented coverage build
  `-DTORCHFITS_COVERAGE=ON` instruments the extension, the torch-free core and
  vendored CFITSIO with `--coverage` at `-O0` (IPO off) for gcovr reports; the
  option fails at configure time on a compiler without gcov support.

### Dependencies
- packaging: Require numpy 2.4.6 and pyarrow 25

## [1.3.0] — 2026-10-22

### Added
- hdu: Make open() and header inspection torch-free
  (`torchfits.open()` and header/HDU inspection never import PyTorch).
- table: `table.read` (Arrow) no longer imports PyTorch either: the native
  engine exposes column storage through a read-only buffer view, so the Arrow
  destination is torch-free even though the extension stays torch-linked.
- table: `uint16`, `uint32`, and `uint64` tensor columns keep their Arrow dtype
  instead of silently degrading to `int64`.

### Changed
- PyTorch 2.14 lane: wheels are ABI-matched to `torch>=2.14,<2.15`, and the CUDA
  flavors are `cu126` and `cu130` (`cu128` and `cu129` are not published for
  2.14). The extension now builds as C++20, which torch 2.14's headers require.
- Supported Python is now 3.11-3.15. 3.10 is dropped: PyTorch 2.14 is the last
  release that ships `cp310` wheels, and 3.15 is stable as of 3.15.0.
- Python 3.15 support is Linux-only in this release: PyTorch 2.14's cp315
  macOS/Windows wheels were built against CPython 3.15.0b3 headers and crash
  on the first tensor operation outside the main thread
  ([pytorch#200779](https://github.com/pytorch/pytorch/issues/200779)).
  macOS keeps cp311-cp314 wheels; Linux publishes cp315.

### Removed
- Deprecated no-op cache knobs: `torchfits.cache.configure_cache()`,
  `CacheManager.configure_cpp_cache()`, `clear_file_cache(handles=)`,
  `ReadOptions.handle_cache_capacity`, and `TableHDU(col_stats=...)`.

### Fixed
- scripts: Anchor the duplicate-cpp guard to the repository root
- real-data tests: Skip per dataset instead of failing on a partial corpus
- ci: Stop publishing macOS cp315 wheels for the broken torch 2.14 ABI
- table: Accept NumPy scalars as filter literals
- table: Reject NumPy bool literals on every NumPy release
- table: Return a `memoryview` for the VLA offsets fallback so the Arrow
  conversion no longer rejects it with `TypeError`.
- table: Retry a buffered read when an `mmap=True` row slice cannot use the
  mmap layout (VLA, scaled, ASCII) instead of dropping to the row-by-row scan.

### Performance
- table: Wrap native column buffers instead of copying through NumPy
  (the extension exports a read-only buffer view, so fixed columns, numeric
  vectors, and fixed-width byte strings are zero-copy end to end; Arrow keeps
  the tensor storage alive).
- table: Apply the FITS `uint16`/`uint32` offset by flipping the sign bit in
  place instead of upcasting to `int64` and allocating twice.
- table: Wrap VLA offsets and 2-D numeric columns without a second copy.

### Docs
- Finish the 2.14 lane sweep
- Note the macOS Python 3.14 wheel cap

## [1.2.3] — 2026-10-20

### Fixed
- table: Stop listing a nameless column twice in filtered and sliced reads

## [1.2.2] — 2026-10-20

### Added
- `InterquantileScale.compute_scale()` returns the scale statistic without
  changing the cached state used by `inverse()`; `eps` must be finite and positive.
- transforms: Expose interquantile scale statistic

### Fixed
- build: Avoid CUDA discovery for CPU extension
- header: Unfold HISTORY/COMMENT lists instead of a std::bad_cast
- schema: Keep nameless table columns under the readers' COL<i> name

### Docs
- Point parity and real-data evaluation at torchfits-harness

## [1.2.1] — 2026-10-14

### Fixed
- `table.read_torch(where=)` translates negative TNULL sentinels to physical
  nulls via `_tnull_in_tensor` on unsigned integer columns, matching `table.read`.
- `fits_set_bscale` errors during raw image reads now raise `RuntimeError` rather
  than silently reading scaled pixels.
- `write()` with `compress=True` raises `QuantizeError` when `quantize=` is
  passed for multi-HDU sequence inputs, matching uncompressed sequence writes.

### Removed
- Seven test-only native entry points (`read_full_numpy`, `read_full_numpy_cached`,
  `read_full_unmapped`, `read_full_scaled_cpu`, `read_tensor_from_handle`,
  `read_hdus_sequence_last`, `echo_tensor`) and 32 redundant `hasattr(cpp, ...)`
  probe branches are removed.

## [1.2.0] — 2026-10-14

### Removed
- `torchfits.cpp` legacy alias is removed. The native surface is private
  (`torchfits._cpp`); user-facing code should use `torchfits.read`,
  `torchfits.table`, and `torchfits.open`.

### Fixed
- Scaled BITPIX=8 and BITPIX=16 images are read as float32. 1.2.0rc1 returned
  float64 for every scaled image that was not an integer convention. BITPIX=32
  and 64 stay float64, so 16777217 is not rounded.

## [1.2.0rc1] — 2026-10-07

Candidate for 1.2.0. Same PyTorch requirement as 1.1.3 (`torch>=2.13,<2.14`), Python 3.10–3.14. The differences from 1.1.3:

**Results that change**

- A scaled image that is not an integer convention is read as float64. 1.1.3 used float32, so a BITPIX=32 value such as 16777217 rounded to 16777216. The signed-byte and unsigned conventions (`BSCALE=1` with `BZERO=-128`, `32768`, or `2147483648`) stay integers. `quantize="robust"` is BITPIX=16, so this candidate reads it as float64 too.
- `LogStretch` and `SqrtStretch` keep integer input in floating point. 1.1.3 cast the stretched values back to the storage dtype, so a uint16 image collapsed toward 0 and 1.
- A companion DQ extension of zeros is a mask of valid pixels. 1.1.3 treated every zero as invalid, so mask-aware stats became NaN. Decode a real bitfield with `mask_is_dq=True`.
- `table.read_torch(where=)` drops rows whose compared value is NaN, and a duplicated `TTYPE` keeps the first column. A numeric filter no longer builds a Python index of every kept row; that list is only for strings and variable-length columns.

**New since 1.1.3**

- Header and metadata calls (`read_header`, `read_keys`, `read_shape`, `read_num_hdus`, and the other path-based probes) go through `libtorchfits_core` / `torchfits._core` and do not load PyTorch. `torchfits.open()` still does.
- Arrow reads of fixed columns and flat variable-length values do not import PyTorch. `table.read_torch` and `table.scan_torch` are still the tensor APIs.
- Transforms record calibration state (`STORED`, `PHYSICAL`, `CONTINUUM_NORMALIZED`, `NORMALIZED`) and raise if they would calibrate data twice. Affine transforms propagate inverse-variance and masks. New transforms: `MeshBackgroundSubtract`, `SigmaNormalize`, `AffineTransform`, IRAF zscale (`algorithm="iraf"`).
- Datasets can take spectrum wavelengths, DQ masks, an IFU spectral window, table row shards, and a band list. `rgb(..., dtype=)` can keep a display composite in float32.
- The CLI commands `info`, `header`, `probe`, `verify`, `table`, `copy`, and `setkey` do not import PyTorch. Commands that return pixels do. `-j` / `--jobs` is applied. A repeated `-e` index is an error, and `cutout --box` must hit the image. A tile-compressed image is reported as an image, not a catalog.

**Also fixed since 1.1.3**

- `write(..., quantize="robust")` no longer flattens a sparse image to the global min/max.
- Paths may be `os.PathLike`. Non-ASCII header text is rejected instead of rewritten. A repeated keyword resolves to its first value, including `HISTORY` / `COMMENT` chains.
- A `where=` read rejects a request the same call would reject without a filter, and it no longer drops a variable-length column. `table.update_rows` does not invent rows past the end of the table.
- A failed write no longer destroys the file it was replacing, and deleting the last HDU no longer deletes the file.
- Transforms accept a `{"flux", "ivar", "mask"}` dict, not only a tensor. Non-finite pixels are left out of statistics, so one infinity no longer zeros a `SigmaClip` frame.
- `numpy>=1.26` and `pyarrow>=17`. The wheel ships `_C`, `_core`, and `libtorchfits_core` from one build; a mismatched set fails at import.

## [1.1.3] — 2026-09-09

### Fixed
- `FITSHeaderScale` / `FITSScaleColumns` keep integer inputs as float after
  `BSCALE*x+BZERO` (the unsigned convention `BZERO=32768` on int16 no
  longer wraps; fractional BSCALE is no longer truncated).
- `_median` / `_quantile` promote float16/bfloat16 to float32 (`torch.quantile`
  rejects half dtypes); `LogStretch` upcasts before `1 + a*x` so float16
  no longer overflows to inf.
- `SigmaClip(dim=(), fill="median")` fills with the global median instead
  of a per-element identity.
- `FITSHeaderNormalize` maps integer counts through float64 when the
  storage width is 32 bits or more, so values above `2**24` stay distinct.
- `table.read_torch(where=...)` with no `columns=` returns every column
  (matching Arrow `table.read`); `table.schema(columns=[...])` uses the
  requested field order.
- `FITSFile::read_subset` returns the image's true dtype for degenerate
  (zero-width/height) cutout boxes instead of always float32.
- `HDUList.fromfile` no longer reads every header twice (headers from
  the batch open are reused), and the `HDUInfo.header` binding preserves
  duplicate HISTORY/COMMENT cards.
- `TableHDURef.replace_column_file` mirrors the new `TFORM` into the
  in-memory header (matching `insert_column_file`).
- `Header` constructed from 3-tuples normalizes keys and scalar values
  like every other set path.
- HTTP Range HDU walks account for BINTABLE heap size (`PCOUNT`/`THEAP`),
  so cutouts past VLA columns or compressed images no longer fall back
  to a full-file download when the heap exceeds the scan cap.
- CLI `arith --hdu2` reads operand B once instead of per A-HDU;
  `arith`/`compress` `--out-dir` names strip CFITSIO `[section]`
  suffixes; `stats` upcasts integer images once.
- `bench_arrow_tables.py` uses the current `table.read` signature.
### Changed
- Derived `TableHDU`s (`filter`, `select`, `head`, `add_column`, ...) own
  a copy of the source header, so later mutations of the derived header
  no longer leak into the parent.
- CLI `transform` preserves safe header keys (WCS, EXTNAME, etc.) on
  float outputs instead of dropping the whole header; only scaling
  keywords (`BSCALE`/`BZERO`/`BLANK`, `DATAMIN`/`DATAMAX`) and checksum
  stamps are dropped.
- CLI `compress` resolves IO pairs through the shared batch resolver.
- `get_cache_stats` no longer reports counters that were never updated.
- Removed the unreachable `tzero is None` branch in `fits_schema`.

### Added
- `InterquantileScale` transform for robust scaling by interquantile range;
  `FitsStagedCutoutIterableDataset` can load companion HDUs (e.g. label or
  mask maps) alongside the image HDU (#241).

### Docs
- Documentation rewritten in plain user-facing language: internal tracking
  codes and process jargon removed, benchmark and install pages glossed.

## [1.1.1] — 2026-08-29

### Fixed
- `table.read_torch(where=)` drops TNULL sentinels and uses range-safe
  compares, matching Arrow `table.read`.
- Robust-quantize BLANK pixels are NaN on `torchfits.read`, including
  uncompressed scaled images. Native IEEE float/double HDUs
  keep Inf and signed zero (`fits_read_img` nulval is only for BLANK
  and compressed tiles; CFITSIO `fnan` would otherwise replace them).
- `torchfits copy` is a byte copy (`shutil.copy2`); same-path I/O is
  refused; `HDUList.write` to an existing path uses tempfile+replace.
- `TableHDURef.head` composes an existing row window.
- Header cache hits clone `Header` from cards; `raw_scale` reaches the
  fallback reader.
- `replace_hdu` strips stale `Z*` cards; checksum rewrites restamp when
  the input had stamps; `verify_checksums` reports `present`.
- Table `.fits.gz` / `.zip` refuse the buffered pread path; TSBYTE mmap
  matches CFITSIO; TFORM repeat overflow raises.
- CLI: unsigned `diff` min/max, Ctrl-C exit 130, JSON without NaN.
- HTTP Range cutouts of integer images with `BLANK` fall back to CFITSIO
  so missing pixels are NaN rather than the sentinel code.
- Writing an already-decoded float with a copied integer header drops
  `BSCALE`/`BZERO`/`BLANK` so CFITSIO does not scale twice (CLI cutout
  and arith).
- Quantized table `TNULL` values are Arrow nulls, so `where="V IS NULL"`
  matches. Native float NaN without `TNULLn` is unchanged.
- Import sets `KMP_DUPLICATE_LIB_OK` when unset (macOS libomp).
- build: Portable sha256 verification in vendor.sh (macOS runners)
- changelog: Rank final tags above prereleases in latest_tag
- build: Select sha256 tooling by OS, not binary presence

- Completed the 1.1 correctness review for silent NaN/TNULL/copy bugs (#237)
- Completed the 1.1.1 release-readiness review (19 tracked findings closed)

### Changed
- `torchfits._cpp` no longer re-exports undocumented `_C` names.
- Root `to_astropy(path)` delegates to `table.to_astropy`.
- `read(hdu=[...], mmap=False)` and path-list batch honor mmap.
- `quantize=` on `HDUList` + `compress=` raises instead of being ignored.
- Linux wheels install `bzip2-devel` in manylinux so `HAS_BZIP2` matches
  macOS.
- Sanitizer CI uses the pixi `test` env (not uv) and quotes cmake
  define flags so bash does not split on `;`.

### Docs
- Benchmark headline cites git-mirrored `exhaustive_*_20260807_013736`.
  GPU copy is host-decode then `device=`. Complex columns are Partial on
  Arrow. Release runbook uses OIDC, not a PyPI token. Windows is
  unsupported. `CacheConfig.max_files` is a no-op.

### Added
- 1.1.1 identity-check test suite and example-gallery additions

## [1.1.0] — 2026-08-26

Feature + correctness release on the same 2.13 torch ABI lane. New
capabilities: checksum-stamped writes, GIL-free hot reads, clean
truncated-file errors, high-fidelity Astropy interop, memory-bounded
streaming filters, multiprocess-safe remote downloads, auto-adaptive
FITS RGB, and native whole-file `.bz2` FITS reads — plus a
major-release-readiness review that cleared a round of silent-corruption,
thread-safety, and supply-chain fixes.

### Features

- **Native whole-file `.bz2` FITS reads** on builds with bzip2 support
  (capability flag `torchfits._C.HAS_BZIP2`; vendored CFITSIO links
  libbz2 from the conda prefix *or* the system): every reader entry point
  decompresses transparently, while direct-I/O fast paths automatically
  route through CFITSIO. Writing a `.bz2`-named output is rejected —
  CFITSIO would silently create an uncompressed file; use
  `compress="BZIP2_1"` for tile compression instead.

- **`transforms.rgb(*bands)`** auto-adaptive RGB from 1–7 aligned filters
  (shortest wavelength first): scarlet-style mix, per-band sky-median
  subtract + MAD equalize unless `calibrated=True` / `zeropoints=`,
  fitspng-style MAD stretch, coupled asinh, saturation, and sRGB.
  NaN mosaic holes stay black (they are not treated as sky).
  Scene classification is blow-out-safe: a bright extended object (planet
  disk, galaxy core) whose post-equalize p90 towers above the noise is
  stretched against its own p90 instead of the faint-feature anchor, so
  extended targets never clip while deep/star fields keep their stretch.
  `lupton_rgb` stays the Astropy-parity 3-band mapping (reddest first).
- **`write(..., checksum=True)`** stamps CFITSIO `DATASUM`/`CHECKSUM`
  keywords on every HDU at write time (all payload types, compressed
  included); verify later with `torchfits.verify_checksums`.
- **Multithreaded reads scale**: hot C++ paths (`read_full`,
  `read_full_numpy`, header/shape/HDU-count probes) now release the GIL
  for open + I/O, so DataLoader threads no longer serialize behind one
  Python thread during disk or network access.
- **Truncated files raise instead of crashing**: mmap table reads,
  filtered scans, and row updates validate the header-claimed extent
  against the real file size and raise a clear "truncated" error rather
  than SIGBUS-killing the interpreter.
- **Multi-chunk buffered reads are correct again**: tables whose rows
  span more than one 16 MiB scratch chunk (payload > ~16 MB with caching
  disabled) could read from an unsized staging buffer after a prefetch
  rewrite — slow, garbage results on wide/mixed projections. Buffer
  rotation now happens only while prefetching; regression tests pin
  >16 MB reads against astropy.
- **High-fidelity `table.to_astropy()`**: TNULL-bearing columns become
  real `MaskedColumn`s (no more object-dtype degradation), TUNIT maps to
  `.unit`, and fixed-size vector columns keep their `(N, repeat)` shape.
- **Memory-bounded streaming filters**: `scan(..., where=...)` now
  evaluates predicates per batch as rows stream past — peak RAM tracks
  `batch_size`, not table size. Hidden predicate columns are projected
  out after filtering, and a fully filtered-out scan still yields one
  typed empty batch.
- **Multiprocess-safe remote downloads**: concurrent DataLoader workers
  sharing a cache directory are serialized by an OS file lock (exactly
  one fetch per URL), interrupted transfers resume via `If-Range`
  validators (stale partials restart cleanly instead of producing hybrid
  files), and servers without `Content-Length` trigger an explicit
  completeness warning.

### Changed

- **`torchfits convert` PNG default is auto RGB** (`--recipe auto`): 1–7
  files, blue→red order, `--brightness` / `--saturation` /
  `--calibrated` / `--zeropoints`. `--recipe lupton` keeps the previous
  3-band reddest-first `--q` / `--stretch` mapping.
- **Scalar-column shapes are now rank-1 everywhere**: FITS repeat==1
  columns read as ``(N,)`` through every path — `hdul[n].data[col]`,
  `hdul[n][col]`, `TableHDURef`, `read_torch`, `iter_rows`,
  `to_tensor_dict`, streaming chunks, and buffered/mmap reads alike.
  Vector columns (repeat>1) keep their shapes; packed string columns are
  never squeezed. Completes the accessor-only squeeze shipped in #234.
- `read_torch(start_row=..., where=...)` now filters **within** the row
  window, matching `table.read(row_slice=..., where=...)` and the Arrow
  engine. Previously the two entry points returned different populations
  for the same query.
- WHERE negation follows SQL three-valued logic on every engine:
  `NOT (X == 5)`, `X NOT IN (...)`, and `X NOT BETWEEN ...` exclude NULL
  rows exactly like their unnegated counterparts.
- TNULL sentinel values can no longer satisfy numeric predicates on the
  C++ pushdown / torch-mask paths; sentinel-only matches are excluded so
  all engines return identical rows for the same query.
- Batch fast paths (`read(list_of_paths)`, list-of-HDUs) honor
  `fp16` / `bf16` / `raw_scale` instead of silently returning raw data.

- `torchfits.cpp` is deprecated in favor of private `torchfits._cpp`;
  every attribute access warns. No-op native cache stubs (`configure_cache`,
  `get_cache_size`, `clear_file_cache`) left the public surface.
- `TORCHFITS_CFITSIO_CACHE_MB/_FILES` env vars removed; they configured a
  native cache that no longer exists. `cache.configure_cache()` /
  `CacheManager.configure_cpp_cache()` remain as documented no-ops emitting
  DeprecationWarning for one cycle.
- `write_tensor()` accepts `checksum=` for parity with `write()`.
- `torchfits.open()` accepts only `mode="r"`; in-place update modes are
  rejected with an actionable error.
- `TensorHDU.chunks()` is implemented: lazy row-band slabs equal to slices
  of `to_tensor()`. It previously called a binding that never existed and
  always raised AttributeError.
- `DataView.dtype` reports convention dtypes (uint16/uint32/int8) matching
  reader output rather than raw storage BITPIX.
- TableHDU schema caches hold strong header refs so GC id-reuse cannot
  serve stale schemas; `select()` rejects unknown columns and
  `head()` validates its argument.
- Vendored CFITSIO fetches are sha256-pinned and verified; unpinned tags
  fail closed unless `TORCHFITS_VENDOR_ALLOW_UNPINNED=1`; "latest"
  resolution removed. Conda/pixi builds compile the same pinned+patched
  CFITSIO as the wheels — PLIO buffer fix + BZIP2_1 on every channel.

### Fixed

- **BIT (`'X'`) table columns wrote corrupted bits** when `repeat % 8 != 0`
  (e.g. `'12X'`): both the initial writer and the buffered row-update
  writer passed flat element runs to `fits_write_col(TBIT)`, which maps
  them onto raw data-unit bits ignoring per-row padding. Every write call
  is now confined to a single row; verified byte-exact against astropy for
  8X/12X/16X/23X across all three write paths.
- Buffered table reads no longer leak a closed fd after a transient pread
  failure — a recycled descriptor could later serve an unrelated file's
  bytes as table data.
- Cached reads are isolated from caller mutation: in-place edits of a
  returned tensor no longer poison subsequent identical reads (the default
  read cache stores/hands out private copies).
- `replace_hdu` header preservation drops stale `BSCALE` / `BZERO` /
  `DATASUM` / `CHECKSUM`; grafting an unsigned-convention BZERO onto new
  float data previously made every reader misinterpret the replacement.
- `SigmaClip`: a single NaN no longer wipes the whole frame (valid mask is
  seeded from finite values even without a user mask); median fill of
  fully-masked groups yields 0 instead of NaN.
- `GlobalScalarNorm`: negative statistics divide sign-preservingly instead
  of exploding to ~1e30 scales; `inverse()` round-trips exactly; NaN no
  longer poisons `mean` / `rms` statistics.
- WHERE string literals survive parsing: `NAME == 'AT&T'` matches `AT&T`
  (not `AT AND T`), FITS doubled-quote escapes work (`'O''NEIL'`), and
  unterminated quotes raise instead of mangling.
- Header parser: LONGSTRN chains keep assembling correctly when any card
  carries a comment, and ESO `HIERARCH` cards parse to typed values under
  their full keyword (`ESO TEL AMBI TEMP -> 12.5`).
- Thread-local HDU metadata cache rotates its generation id when an
  out-of-band file replacement is detected, so stale shape/dtype/scale
  cannot be paired with new bytes on the mmap path.
- Unsigned-convention detection tolerates floating-point imprecision in
  stored `BZERO`/`TZERO` uniformly for images *and* tables (a file whose
  offset was serialized as 32767.999… now reads as uint16/uint32 on every
  path).

- **Compressed-image null pixels decode as NaN** (was silent 0): the null
  probe targeted a CFITSIO symbol that exists in no upstream release.
  ZBLANK is probed directly and float CompImage reads always pass NaN
  nulval. Regression suite vs astropy: tests/test_compressed_nulls.py.
- **`torchfits arith` no longer wraps/truncates integer images**: ops run
  in int64/float64 with saturating cast-back plus warning; `--dtype`
  overrides; div produces floats under `auto`.
- **`torchfits stats` works on unsigned-convention images**: min/max run
  after upcast instead of raising on missing uint reduction kernels.
- **`quantize="robust"` maps NaN/Inf to BLANK sentinel codes** with the
  keyword written, instead of packing non-finite values into valid codes
  that dequantize as real data.
- **WHERE float equality is engine-independent**; **schema() stops
  lying about complex columns**; **row windows keep VLA/string
  columns aligned**; **scan(mmap=True) handles scaled tables and
  ASCII HDUs**; chunk buffers zero-initialized; read_batch
  warnings document skip semantics; interop kwargs no longer leak to
  pandas; FITS numeric parsing accepts D-exponents / rejects `1_0`.
- **Transforms are functional** (no caller-tensor mutation via `.to()`
  aliasing); medians interpolate like numpy/astropy;
  SigmaClip/AsymmetricSigmaClip gain `fill="nan"`.
- **Random Groups images fail loudly** instead of decoding garbage.
- **`torchfits diff` treats NaN == NaN**: byte-identical files containing
  NaN pixels compare clean instead of reporting spurious differences.
- `torchfits --transform -J` fan-out builds one transform instance per
  worker file, so stateful transforms never share `_last_state` across
  threads.
- **Thread-safety**: TensorHDU reads use private per-call handles; shared
  TableReader instances serialize I/O. Stale-cache windows after
  header mutations closed by invalidating SharedReadMeta/readers in the
  header-card/key/checksum writers.

<!-- Per-commit one-liners below are maintained by
     scripts/update_changelog.py; do not delete without checking
     `pixi run changelog-check`. -->
- packaging: SPDX license expression for license-files; boundary test tracks _cpp move
- tables: Engine-aligned WHERE floats, honest complex schema, aligned windows, streaming fallbacks
- cli: Integer-safe arith, uint stats, NaN-aware diff, per-worker transforms

### Security

- `read_hdus` enforces the same SSRF/path guards as every other entry
  point (loopback/link-local/private targets were reachable before).
- HTTP credentials (`TORCHFITS_HTTP_TOKEN` / `TORCHFITS_HTTP_AUTHORIZATION`)
  are stripped when a redirect crosses origins; kept only for same-origin
  hops and plain http->https upgrades.

### Performance

- Policy/meta caches (`image_meta`, cold-nommap, auto-mmap, hdu-type) are
  validated against the file's stat signature, eliminating stale dispatch
  after in-place rewrites. Measured cost of the validation: ~1.6 us per
  `os.stat` on this host.
- Cached reads now hand out private copies, so callers can mutate results.
  Measured on a 64 MiB float32 image (local NVMe): uncached read 46.5 ms
  (~1.4 GB/s) vs warm cache hit 45.3 ms including the isolation copy — a
  hit still beats the I/O it replaces, and repeated table hits stay
  sub-millisecond. If a cached-hot workload regresses measurably for you,
  `read(..., cache_capacity=0)` restores v1.0 semantics at the cost of
  re-reading.
- Full CPU + CUDA exhaustive benchmark re-runs on Linux CANFAR headless (published
  CSVs `exhaustive_cpu_20260807_013736` / `exhaustive_cuda_20260807_013736`
  under `docs/assets/bench/`; lab profile, mmap on+off matrix, 3057 + 4315
  rows): **100% of significant image comparisons won on both hosts**.
  Exactly one case family remains where a peer leads: narrow-table full
  reads with `mmap=False` trail fitsio by 21-36% on CPU and 8% on CUDA
  (buffered path stages whole rows; single-pass decode lands in 1.2).
  Image HCOMPRESS lags vs fitsio are sub-1.03× noise. A double-buffered
  chunk prefetch now overlaps the buffered path's I/O with decode for
  payloads >= 64 MB (gated from an earlier 4 MB threshold after CANFAR
  A/B showed thread handoff regressing warm-cache 13 MB tables).
  Benchmark harness fairness fixes: device synchronization on GPU timings,
  seeded interleaving order, medians over means, and cache-symmetric peer
  comparisons.
- Multi-HDU writes flush process-global caches once per operation instead
  of twice per HDU.
- BIT (`'X'`) writes now issue one `fits_write_col` call per row; only
  tables containing bit columns pay for the extra calls.

### Added

- Table mutations warn on silent value loss: float payloads into integer
  columns (truncation/non-finite counts), out-of-range integers, non-ASCII
  characters dropped from string columns, and over-width string clipping.

<!-- Auto-maintained one-liners (scripts/update_changelog.py). -->
- io: Native whole-file .bz2 FITS reads on bzip2-capable builds

### Dependencies

- Vendored CFITSIO updated to **4.7.0** for wheel, source, conda and pixi
  builds alike (`extern/VERSIONS.txt`, sha256-pinned): every channel ships
  the PLIO buffer fix and BZIP2_1 support (see [architecture](architecture.md)).

### Docs

- Scalar-column shape contract documented; architecture note reconciled
  with the wheel-vs-conda CFITSIO split.
- Corrected inaccurate benchmark and compatibility claims in the docs and
  toned down unverifiable ones
- changelog: Versionless Unreleased + generator tooling; refresh roadmap
- Changelog entries curated under Unreleased; changelog-check green
- io: Document BZIP2_1 availability, lossiness and interop caveat in write()

## [1.0.0] — 2026-08-09

Version cut on the 2.13 torch ABI lane: buffered table reads through a
thread-local reader cache (process-wide eviction, stat-identity stale guard),
single-open insert/update of table rows, and torch-mask predicate
materialization. Final pre-release checks complete; awaiting collaborator
docs/usability testing before the tag.

### Added

- `torchfits.to_astropy()`: Direct conversion of PyTorch tensor dictionary
  structures to Astropy `Table` instances via zero-copy Arrow intermediate buffers.
- Streaming ML Datasets: `FitsCubeIterableDataset`,
  `FitsSpectrumIterableDataset`, and `FitsStagedCutoutIterableDataset`
  with rank and world size sharding for distributed PyTorch training.
- MegaCam cosmic-ray denoise example (`example_megacam_cr_denoise.py`):
  Noise2Noise on real dark/bias calibration twins (zero-field N2N), with
  self-normalizing pair transforms, held-out CCD evaluation, and honest
  transfer metrics (CR suppression, star fluxes, background, noise-injection test).
  Full rationale and results: [Denoise pipeline](denoise-pipeline.md).
- `scripts/fetch_cfht_calib_frames.sh`: idempotent download of CFHT MegaCam
  darks/biases from the CADC data service.
- `scripts/canfar_denoise_incontainer.sh` + `scripts/launch_canfar_denoise.sh`:
  headless Skaha job running the denoise example on a CUDA GPU (defaults to
  the 4-epoch setting; longer fixed-LR runs diverge — see the pipeline page).
- Denoise example writes a before/after gallery figure
  (`examples/output/megacam_cr_denoise_dark.png`, rendered in the ML guide
  and the pipeline page).
- Exemplary science-pipeline benchmark (`bench_science_pipeline.py`: robust
  sigma-clipped coadd + ML cutout serving, torchfits vs astropy) with
  per-stage code-lines rows (`bench_contract.code_lines`); `bench-denoise`
  pixi task for the MegaCam CR-cleaning benchmark.

### Performance

- Cached table reader: `read_table`/`read_batch` reuse an open CFITSIO handle
  per thread instead of open/read/close per call; benchmark-host side effects
  drop from ~5861 to ~750 minor faults per read after warmup; isolated
  `narrow_1000000` `read_full` window 17.8 ms -> 6.7 ms (lab window,
  `exhaustive_cpu_20260807_082144_reader_cache`).
- `exhaustive_cpu_20260807_082931_reader_cache` run: fitstable
  `read_full` ratio vs astropy 1.365x -> 1.072x; `predicate_filter` on
  `narrow_1000000` 16.60 -> 11.01 ms (1.21x -> 1.64x vs astropy); selective
  10.68 -> 9.33 ms (1.50x -> 1.71x) via torch-gather `where=` (mmap off, lab).
  The `_082144` / `_082931` run CSVs were lost in a local workspace reset
  (noted in `benchmarks.md`); the numbers survive in the benchmarks page's
  generated tables, and the reader-cache direction was spot-verified on
  current HEAD 2026-08-09 (`narrow_1000000` `read_full`: torchfits 7.9 ms vs
  astropy 16.5 ms, mmap on).
- Insert/update rows open the table once per operation (`6d2338c`).

### Fixed

- Read-then-mutate regression: appending rows after a cached read no longer
  hits CFITSIO error 104 (reader cache eviction is now process-wide, covering
  cross-thread writers).
- Stale reads: replaced files (new inode) are re-detected via stat identity;
  cached pread handles are dropped, never serving old data.
- Schema metadata with nanobind >= 2.14 (dropped str->int coercion):
  `tnull`/`bscale`/`bzero`/null values parsed from header strings instead of
  raising `std::bad_cast` on the write path.
- Tile compression: reject unsupported floating-point payloads on PLIO_1 writes with a clean ValueError.
- Table mutation & schema: strict validation for VLA and object dictionary-table columns.
- Stats transforms accept integer dtypes (BZERO-scaled `read_subset` results
  come back as UInt16, which torch cannot reduce): helpers upcast to float32
  (int64 keeps precision as float64), masked fills use dtype-safe sentinels,
  and `SigmaClip` promotes integer inputs instead of raising.

### Dependencies

- Vendored CFITSIO at the 1.0.0 tag: **4.6.4** (`extern/VERSIONS.txt`).
  (An earlier revision of this entry claimed 4.7.0; that bump landed after
  the tag and is recorded under [Unreleased] below.)

### Packaging

- Linux wheels now cover **x86_64 and aarch64** for CPython **3.10–3.14**
  (cibuildwheel 4.1; GHA `ubuntu-24.04-arm` for aarch64). macOS arm64 is
  unchanged; run `bash scripts/cibuildwheel.sh` on a Mac to build locally.
- PyPI no longer receives an sdist — `pip install` cannot fall back to a
  source compile (the rc5 trap on Ubuntu 26.04 / Python 3.14).
- Wheel cmake args no longer point `CUDA_TOOLKIT_ROOT_DIR` at conda.
  CUDA torch at runtime is the same CPU-linked wheel; verify on CANFAR with
  `scripts/verify_wheel_cuda_canfar.sh`.

### Docs

- Benchmark tables refreshed from the 2026-08-07 exhaustive runs (CPU + CUDA);
  `docs/assets/bench/` mirrors the surviving 2026-08-07 CPU/CUDA run CSVs.
- Denoise pipeline page with honest dark-vs-bias results and stated
  limitations; MegaCam CR-cleaning section in the ML guide; examples index
  row.

## [1.0.0rc5] — 2026-08-06

Fifth release candidate on the 2.13 torch ABI lane; adds prerelease-aware release
tooling, a root cache reset entry point, and the macOS compressed-float parity fix.

### Added
- `clear_all_caches()` — root-level clear of in-process *and* disk caches
  (including `cache_root()` downloads/samples); `clear_cache()` stays
  in-process-only by default.
- CI/scripts: `release_lane.py --prerelease rc<N> --apply` renders a lane's
  release version plus a PEP 440 prerelease suffix (e.g. `1.0.0rc5` on the
  2.13 lane) across all five pinned files; `--check` / `check-lane` accept rc
  states as the lane base; unit tests cover suffix render/check/reject paths.
- Opt-in robust float→int16 packing: `write` / `write_tensor(..., quantize=)` and
  `table.write(..., quantize=)` (`"robust"` or `{"lo_q","hi_q","keep_zero"}`).
  Default remains native float (`BITPIX=-32` / float `TFORM`).
- Example: `examples/example_quantize_int16.py`.
- CLI `compress` / `decompress`: multiple inputs via `--out-dir`; `--split
  file|hdu` (one output per file or per image HDU); `-j/--jobs` = PyTorch
  intra-op threads; `-J/--file-jobs` = multi-file thread pool.
- CLI `-J/--file-jobs` on `verify` / `stats` / `arith` (and compress).
- CLI `arith`: image–image operand, multi-HDU stack+ATen, multi-file `--out-dir`.
- CLI Wave 2: batch `copy` / `transform` / `cutout` via `--out-dir` + `-J`;
  `stats` `std`/`median`; `compress --algorithm`; `header -k` wildcards;
  `setkey --delete` / `@list` via CFITSIO `fits_delete_key` (keeps compression).
- Docs: CPU-only (no CUDA libs) install recipe; “not only for ML” blurb;
  roadmap **2.0** native engine / GPU-direct (drop CFITSIO).
- Packaging: `torchfits[cpu]` / `torchfits[cuda]` extras (both **Linux-only**
  — macOS no-ops, MPS ships in the default wheel) plus one-line CUDA/CPU
  install recipes (PyPI's default torch already bundles CUDA on Linux
  x86_64; CUDA builds also run on GPU-less machines via CPU fallback).
- Docs: full docs↔code sync review — one-line pinned installs in quickstart /
  CLI docs, `write()` payload types corrected (no top-level ndarray),
  CLI-recipe transform kwargs documented, architecture freshness rc5.
- CI/scripts: `check-torch-pins` resolves the `[cpu]` / `[cuda]` extra pins
  against the PyTorch indexes on the wheel ABI lane, run as the first step of
  both CI jobs and the wheel-build workflow so lane drift fails fast (CI lint
  job, build_wheels tests + wheel jobs, `ci-local`). macOS passes vacuously
  (both flavor pins are Linux-only); the doc-drift guard now also requires
  every extra's exact pin string (e.g. `torch==2.10.0+cpu`) to appear in
  install.md / README; unit tests cover the lane guard, the marker-skip
  path, the missing-extras failure, and the exact-pin doc-drift check.
- Lossless compressed float writes: GZIP_1 and integer RICE_1 no longer
  silently quantize (`fits_set_quantize_level(0)`); float RICE_1 /
  HCOMPRESS_1 keep CFITSIO default quantization (lossless unsupported),
  matching astropy/fitsio defaults. Documented in `io.write()`.
- Compression matrix suite (48 tests): all algorithms × int dtypes with
  astropy oracles, PLIO range rejection, float quantization bound,
  per-algorithm cutouts, fpack byte-identity.
- Output-parity suite (`tests/test_output_parity.py`, 69 tests): bitwise
  cross-library read parity (torchfits == fitsio == astropy), write
  round-trips through fitsio for every compression type + quantize +
  LONGSTRN + uint64 rejection, seeded fuzz-lite sweep.
- Bit-faithful write/read fidelity suite (55 tests) with astropy as an
  independent oracle.
- `BZIP2_1` image codec (vendored CFITSIO patch, opt-in via
  `TORCHFITS_USE_BZIP2`, default ON when libbz2 is available; not part of
  the FITS standard — astropy refuses it).
- CANFAR matrix bench mode: any python × torch lane × device grid from a VOS
  wheel bundle (`scripts/launch_canfar_matrix_grid.sh`), 41-leg grid run.

### Changed
- `open_subset_reader` mmap path covers unsigned FITS conventions (BZERO/BSCALE).
- Warm `read_shape` hits shared image-info cache; `read_header` caches cards LRU.
- Landing one-liner + transparent nav/favicon logos; contributing / release
  checklists aligned with verify tiers (`preflight-push` / `ci-local` /
  `release-gate`).
- `torchfits header` text mode dumps **all HDUs** in fitsheader-style blocks.
- CLI parallelism docs: `-j` (torch) vs `-J` (file workers).
- `setkey --rename` / `--delete` remove keywords via CFITSIO delete (no
  decompressing rewrite); `--split hdu` rejects colliding stems.
- `table.read_torch(..., where=)` applies a torch mask after reading projected
  columns; dialect is simple compare / `BETWEEN` / `AND` only (full dialect on
  `table.read`).
- `write()` no longer rejects numpy arrays: torchfits.write(numpy_array)
  writes image HDUs (plain, quantized, compressed) instead of raising
  TypeError. Fixed the public-API bug where docs documented broken behavior.
- LONGSTRN/CONTINUE read+write: header values > 68 chars assemble via
  CONTINUE chains (`&` + bare CONTINUE) on read and
  `fits_update_key_longstr` on write.
- uint64 image/table writes raise `ValueError` with guidance (was an
  unsupported-column error); the rejection covers numpy table columns too.
- TSCAL/TZERO scaling applied to FLOAT/DOUBLE table columns; scaled tables
  fall back to buffered (non-mmap) reads with physical values.
- int8 images use the BZERO=-128 signed-byte convention instead of raw bytes
  without BZERO (values ≥ 128 corrupted on read); unsigned table prep
  registers untouched columns in the synthesized schema.
- ASCII string columns use code-first `Aw` tforms; `fits_schema.parse_tform`
  understands the ASCII `Aw` form so `update_rows` stops truncating ASCII
  strings.
- LOGICAL decode accepts `'T'` / `'1'` / `1` (CFITSIO returns converted 1/0
  on `fits_read_col(TBYTE)`); uint64 images (BZERO=2^63) detected as scaled
  instead of read raw.
- `Header.remove` fast path for huge HISTORY lists; 20k-delete regression
  smoke.
- TableHDU caches version-gated on the header (were stale after TTYPE/TFORM
  mutation).
- HCOMPRESS uses 2D 16-row tiles like fpack's default (1D tiles rejected by
  CFITSIO with status 413).
- Concurrency: Python FITS-cache LRUs and the thread-local metadata cache are
  lock-protected / size-bounded for concurrent reads; uint16 BZERO offset is
  fused into the SIMD bswap mmap path.
- Bench docs: multi-host GPU/CPU results from the CANFAR matrix grid.
- Bench docs: rc5 re-run snapshot — CANFAR CPU
  `exhaustive_cpu_20260806_012620`, CUDA `exhaustive_cuda_20260806_012651`,
  local CPU `exhaustive_cpu_20260806_022603`. CUDA 100% fits win rate
  (smart/specialized), fitstable ≥98.9%; only residual lags are
  table `read_full` / predicate rows (≤1.15×, fitsio/astropy) and
  HCOMPRESS_1 (≤1.03×).
- Bench labeling: the per-platform results table derives the platform from the benchmark
  data (`metadata` device field / `host` column token), not the run-id tag —
  the local bench script names every run `exhaustive_mps_*` regardless of
  platform, so a CPU run on a Linux box used to be mislabeled "macOS arm64 /
  MPS". The script now tags runs `exhaustive_cpu_*` on non-Darwin hosts.
- SSRF hardening waves: private/loopback/link-local/reserved-address guards
  on read_header, read_batch, HDU write paths, and public cpp; `scan_polars`
  guards before importing optional polars.

### Fixed
- macOS compressed-float parity: the vendored CFITSIO now builds with
  `-ffp-contract=off` (clang/aarch64 FMA contraction shifted low-ULP bits of
  decompressed float tiles, e.g. exact `0.0` read back as ~1.9e-16); the
  compressed-image parity suite additionally allows ≤1 dtype eps vs
  fitsio/astropy on macOS, staying bitwise-exact everywhere else.
- Table int16 columns with `TSCAL`/`TZERO`: disable CFITSIO auto-scale on read
  before casting, then apply scale in memory (avoids int16 overflow).
- Silent data loss / corruption fixes: compressed float writes silently
  quantized by CFITSIO defaults (documented behavior change above); int8
  images without BZERO corrupted values ≥ 128; table column ordering scrambled
  on rewrite (unordered_map → ordered vectors); ASCII string columns truncated
  to one character on `update_rows`.
- PLIO heap overflow in vendored CFITSIO (`imcomp_calc_max_elem` sizing, ASAN-
  confirmed 16-byte overwrite on incompressible data), fixed by auto-applied
  patch; bzip2 image codec re-enabled upstream.
- LOGICAL (T/F) decode accepts all of `'T'`/`'1'`/`1`.
- `scan_polars` guarded before importing optional polars.
- CI lint packaging dep fix; astropy < 6.0 uint32 tile-compression test
  failures fixed; py3.10 uint32 astropy oracle skipped below 7.0.
- `check-torch-pins` misleading pass on rc states: `main()` re-initialized the
  `failed` flag after the lane-consistency loop, so a genuine `[FAIL]` line
  never gated CI (exit 0), and `lane_for_version` rejected the `rc<N>`
  prerelease suffix — the gate re-fired a spurious FAIL on every rc cut.
  Suffix is now accepted as the lane base and lane-consistency failures
  propagate to the exit code (regression tests added).

## [1.0.0rc4] — 2026-07-20

Fourth release candidate for collaborator testing after prep / deep-review cleanup.

### Removed
- Root aliases `read_table`, `stream_table`, `read_table_rows`, `get_header`,
  `get_batch_info` — use `table.read_torch` / `table.scan_torch` / `read_header` /
  `read_batch_info`.
- Spectral and continuum transforms (`spectral.py`, `continuum.py`) — torchfits
  keeps FITS I/O–adjacent viz/ML preprocess only; spectroscopy analysis moves
  out of this package.
- Dead `core.py` / `ChecksumVerifier` — checksums go through `_C` via
  `checksum_api`.
- CLI deprecated aliases `--fitsort`, `--bytes`, `--preview` — use
  `--keyword-table`, `--header-bytes`, `-n`/`--rows`.
- Deprecated `table_module=` dual-path on cache invalidate/clear.
- `table.to_polars_lazy` — use `scan_polars` or `to_polars(...).lazy()`.
- `torchfits.cli.rgb` shim — import `lupton_rgb` / `write_rgb_image` from
  `torchfits.transforms`.
- No-op `handle_cache=` on `read_tensor` and `handle_cache_capacity=` on
  `read_subset` (persistent reuse stays on `open_subset_reader`).

### Added
- Skinny metadata: `read_nrows`, `read_keys`, `read_shape`, `read_hdu_type`,
  `read_num_hdus`, `read_colnames`, `read_extname`, `read_table_info` —
  CFITSIO structural/key queries without a full header dump.
- `open_table_reader(path, hdu=1)` — reusable table handle (mirror of
  `open_subset_reader`).
- `table.read_torch(..., where=)` — fused C++ project+predicate path.
- `FITSHeaderScale.from_path` / `FITSHeaderNormalize.from_path` via skinny keys.
- `transforms.as_module` / `AsModule` — thin `nn.Module` adapter for
  `nn.Sequential`.
- CLI `transform --name Class:key=val,...` constructor kwargs.
- HTTP Range cutouts + vos/vault remote fetch (prior unreleased work).
- Public `TensorHDU.shape_str` / `dtype_str`; optional `FitsTableDataset(labels=)`.

### Changed
- `read()` rejects unknown kwargs with `TypeError` (no silent swallow of
  leftovers like `policy=`).
- Table `read_torch` uses a thin C++ path (skips `read_unified` image probes).
- Datasets `label_key`, `get_image_meta`, benches/examples lean on skinny meta.
- Lazy root `__getattr__` uses a lock-backed attribute cache (no `globals()`
  mutation).
- Library logger uses `NullHandler` (no import-time StreamHandler).
- Bench deficit CSV always lists raw lags; `significance` is `noise` or
  `significant` (floors label only).
- Removed disconnected `benchmarks/bench_fast.py` and pixi aliases
  `bench-fast` / `bench-fast-stable` / `bench-core` (use `bench-fits`).
- Dead private `read_large_table` leftover and unused `_unsigned.py`
  (unsigned paths live in `_read_pipeline` / `write_api` / `fits_schema`).
- Table mutation: single `_mutation_cache_barrier` pre/post; dtype maps via
  `_ensure_dtype_maps()`.
- `FitsTableDataset.__getitem__` returns `(row_dict, label)` for
  `make_loader` / `fits_collate_fn` parity with image datasets.
- Lupton examples/docs use `lupton_rgb(r=..., g=..., b=...)` (reddest → R).
- Example smoke runner auto-discovers `examples/*.py` (skips `_*.py` helpers).
- DataView BITPIX 64 → `torch.int64`; C++ `write_image` supports int8/int64.

### Fixed
- HTTP Range cutouts: NumPy view `byteswap(True)` on frombuffer tensor (this
  torch build has no `Tensor.byteswap`); drop redundant cutout `.clone()`.
- SigmaClip: 0-d `new_zeros(())` fill for `torch.where(..., out=)` (no
  `zeros_like` buffer).
- Filtered table zero-match `where=`: keyed empty tensors (not `{}`).
- **`lupton_rgb`:** Astropy-parity Lupton asinh mapping (per-pixel peak clip).
  Gallery SDSS / MegaPipe figures regenerated with readable stretch.
- **`SubsetReader`:** uncompressed 2D images mmap the data segment once and
  slice+bswap into torch (MegaPipe-class mosaics); CFITSIO `fits_read_subset`
  remains the fallback for compressed / scaled / non-2D.
- Clearer `TypeError` when inferring FITS TFORM from uint16/uint32/uint64.
- `LogStretch.inverse` clamps exponents to avoid float overflow.
- Remote prefetch bookkeeping cleaned after completed downloads (locks retained).
- WHERE `BETWEEN` boundaries no longer use bare `\S+` (operators/parens).
- `fast_parse_header_cards` / `Header` keep empty comments as `""` (not `"None"`).
- Wheel builds pin torch 2.10 ABI (`--no-build-isolation` + before-build install)
  so release smoke no longer fails against a 2.13-built extension.
- Deep-review P0–P4 harden (WHERE OOM gate, batch exception narrowing, HDU close
  race, prefetch errors, mutation cache barrier, NAXIS overflow guard).

### Docs
- Removed-names table lists root `read_table` / `stream_table` /
  `read_table_rows` / `get_header` / `get_batch_info`.
- Core I/O cache section documents root vs `torchfits.cache` layers.
- Examples: `open_table_reader` + EXTNAME `table.read_torch`.
- July 2026 CANFAR/local benchmark refresh: MPS `exhaustive_mps_20260719_143706`,
  CANFAR CPU `exhaustive_cpu_20260719_144337`, CUDA
  `exhaustive_cuda_20260719_144457`; MegaCam `20260719_075555`; ML
  `ml_20260719_145743`.
- Slim transform gallery; real Lupton RGB figure; removed spectral/continuum docs.
- Core I/O docs point at `table.read_torch` / `table.scan_torch` (root aliases gone).
- User Guide [ML with FITS](examples-ml.md): Galaxy Zoo 1 + Legacy Survey one-epoch
  CNN train; MegaPipe mosaic collage + cutout timing.
- Canonical `TORCHFITS_*` env tables in [architecture](architecture.md); slimmed
  duplicates elsewhere.
- `release-gate` runs `docs-contract` (example sync + zensical build) and
  `docs-links` (internal hyperlink crawl of `site/`).

### Examples
- `example_ml_galaxyzoo_legacy.py`, `example_megapipe_cutout_collage.py`,
  `scripts/fetch_cfht_megapipe_sample.sh`.

## [1.0.0rc3] — 2026-07-18

Third release candidate for collaborator testing.

### Docs
- Readability pass on user-facing pages: rc honesty, corrected migration threading
  (private CFITSIO handles since rc2), API notes for EXTNAME / 3D `read_subset`,
  cache vs disk-cache / `make_loader` layering.
- Examples gallery: MaNGA LOGCUBE (`example_manga_logcube.py`), Lupton RGB from
  real SDSS g/r/i (`example_lupton_rgb_sdss.py`, stdlib `bz2` inflate before
  read), CFHT MegaCam MEF cutouts (`example_megacam_mef_cutouts.py`).
- Fill API / cache / loader doc gaps: `TORCHFITS_CACHE_DIR` vs in-process handle
  cache, when `optimize_cache` no-ops on table datasets, `make_loader` vs plain
  `DataLoader`.

### Developer workflow
- Added `AGENTS.md` + `JULES.md` agent configuration: weekly automation
  retargets to bug/perf-only passes; ledger in `.cursor/jules-ledger.md`;
  out-of-scope cosmetic PRs are out of scope.

### Fixed
- **String HDU / EXTNAME:** `read_tensor` and `read_subset` accept `hdu="EXTNAME"`
  (e.g. `hdu="MYDATA"`). `hdu="auto"` still raises a clear `ValueError`.
- **3D subset:** `read_subset` / `open_subset_reader` preserve the leading cube
  axis; window applies to trailing `(y, x)` only.
- **Zero-size cutout box:** a degenerate width or height keeps the other axis
  length (no longer collapses both dims to 0).
- **Table `where=` + TNULL:** filtered reads honor `apply_fits_nulls=True` so
  sentinel nulls do not leak as real values.
- **Remote prefetch race:** `resolve_local_path` waits on an in-flight prefetch
  for the same URL instead of racing a second download onto the same `.partial`.
- **Lupton RGB:** zero-size bands raise a clear error instead of a cryptic
  `RuntimeError`.
- **`.fits.bz2`:** clear `ValueError` when CFITSIO cannot read bzip2-compressed
  paths (decompress first — see Lupton example).

### Docs site
- GitHub Pages deploys **stable** (`/`, latest `v*` tag) and **edge**
  (`/edge/`, tip of `main`) from `docs.yml` — use edge to debug docs without a
  SemVer release. Docs “stable” may be an rc tag; PyPI non-prerelease can lag.

## [1.0.0rc2] — 2026-07-18

Second release candidate on the 1.0 line. CFITSIO concurrent-read correctness,
leftover API/docs/CLI, and cleanup. SemVer `1.0.0` still waits for extended testing.

### Install / compatibility
- Runtime / build metadata: `torch>=2.10` (wheels and pixi stay on the 2.10 ABI
  lane). Source builds embed the detected torch major.minor as the ABI tag.
- Docs: wheels vs source, unified GPU/accelerator install, `configure_for_environment`
  called once at import. Dropped `ipykernel` from `[dev]`.
- Disk cache root: `TORCHFITS_CACHE_DIR` (default XDG / `~/.cache/torchfits`);
  remotes and samples as subdirs; Dataset / `make_loader` honor `cache_dir=`.

### CLI
- Short options: `-e`/`--hdu`, `-f`/`--format`, `-o`/`--out`, `-w`/`--where`,
  `-c`/`--columns`, `-n`/`--rows`, `-k`/`--keyword` (and setkey `-k`/`--key`).
- `header --keyword-table` (deprecated alias `--fitsort`).
- `convert --where` / `--columns` filter+export; optional FITS table out.
- `probe --header-bytes` (alias `--bytes`) / `--timeout`.
- `probe` SSRF guard: blocks private/loopback/link-local/reserved addresses via
  `getaddrinfo` (all records) and re-validates every HTTP redirect hop.

### API / ML
- `read` / `read_header` default `hdu=0` (`hdu=None` still autodetection).
- Dataset peers: `FitsTensorDataset` (general N-D), `FitsImageDataset`,
  `FitsCubeDataset`, `FitsSpectrumDataset` (multi-arm `layout=`, IVAR companions).
- HTTP(S) remote prefetch under the configurable cache root.
- mmap guidance for DataLoader / network FS.
- Lift `_HDUInfo` / `_TableWriteProxy` to module scope with `__slots__`.
- HDU `_repr_html_` uses `scope=col` / `scope=row` for accessibility.
- Individual HDU HTML reprs: keyboard-focusable container + theme-aware borders
  (aligned with HDUList/Header).

### Correctness / bindings
- Concurrent reads open a **private** `fitsfile*` per call (CFITSIO R2); no
  shared-handle LRU across threads. SharedReadMeta + shared raw `fd` remain.
- Python table/subset paths no longer share one cpp handle across threads.
- Table writes ensure C-contiguous buffers (signed-stride safe) before
  `fits_write_col`; image writes force contiguous host tensors before
  `fits_write_img`.
- `write_table_hdu` uses RAII `vector<string>` for `fits_create_tbl` name/ttype
  pointers (no mid-throw `char**` leak).
- `evaluate_where` rejects `== NULL` / `!= NULL` on numeric arrays; prefer
  `isnull` / `notnull` or `table.read(..., where=)`.
- Remove duplicate `num_rows` binding; clean dead `analyze_table` comments.
- `append_rows` / `insert_rows` best-effort rollback via `fits_delete_rows` after
  a failed post-insert write.
- FITS header integer keys use `PyLong_Check` + overflow-checked `TLONGLONG`.
- Empty-primary MEF compressed write HDU indexing fixed.
- Automation integrations: probe SSRF (#216), hoist inner classes (#214), HDU HTML a11y
  (#213/#219).

### Benchmarks / tests
- ML loader: on-disk `size_mb` for compressed cases; pin compressed torchfits to
  `hdu=1` (matches fitsio `ext=1`); missing numeric CSV fields use `None`.
- GPU transports: pass `quick=` into table `_build_cases`.
- Table filter tests assert exact fixture row counts.
- Concurrent same-file image/table read smoke tests.
- Benchmarks: new local MPS run `exhaustive_mps_20260718_180230`; Linux CPU/CUDA
  hosts remain the rc1 benchmark runs until CANFAR is re-driven against this tag.

### Docs / transforms
- Mermaid diagrams in architecture (zensical superfences).
- Architecture: per-read handles, deliberate skip of CFITSIO iterator/`where`.
- Roadmap: CFITSIO 1.1 leftovers + permanent design choices from the design review.
- Advanced transforms frozen for 1.0; Lupton RGB wrapper in `transforms.lupton_rgb`;
  richer multi-band RGB deferred to 1.1.
- MegaCam cutout bench: ZNAXIS-aware HDU discovery; peer fitsio ranking;
  materialize-once baseline; payload-based throughput (not whole-file MB/s).
- Docs landing: lean browse grid; nav uses mark-only logo (`torchfits-logo-mark.png`).
- Vendored CFITSIO docs pin **4.6.4**; note `fits_iterate_data` intentionally unused.
- cfitsio-direct: Rice + optional MegaCam `cutout_rep` jobs.

## [1.0.0rc1] — 2026-07-17

Release candidate for the 1.0 API. SemVer `1.0.0` waits for post-rc extended testing; do
not treat this tag as the final 1.0.0 freeze.

### Changed

- **`verify` / `verify_checksums`: missing checksum keywords are success.**
  Files without `DATASUM`/`CHECKSUM` now return `ok=True`,
  `status="no_checksums"`, CLI text `OK (no checksum keywords)`, **exit 0**.
  Previously CLI exited **4** (FAIL). Aligns with `fitsverify` (missing
  keywords are not corruption). Scripts that treated any nonzero verify exit
  as “bad file” must key off `status == "fail"` / exit 4 instead.

- **Root table helpers deprecated.** `read_table`, `stream_table`, and
  `read_table_rows` emit `DeprecationWarning`. Prefer `torchfits.table.read`
  / `read_torch` / `scan_torch`.

### Fixed

- **`ArcsinhStretch` / `LogStretch`: validate `a > 0` in `__init__`.**
  Previously `a=0` silently produced `NaN` (div-by-zero in `inverse` /
  `forward`). Now raises `ValueError` with a clear message. (`transforms/stretch.py`)

- **`_normalize_row_slice`: reject negative `stop` with `ValueError`.**
  Previously `slice(0, -1)` silently returned 0 rows — the function cannot
  resolve negative indices without knowing the total row count. Now raises
  `ValueError` with an actionable message. (`_table/utils.py`)

- **Empty `WHERE` / `row_slice` / `rows` results: preserve column schema.**
  Previously all empty-result paths returned `pa.table({})`, losing all column
  names/types and causing `KeyError` on valid queries (e.g. `where="ID > 9999"`
  on a table with no matches). New `_empty_table_with_schema()` helper builds
  typed empty tables from FITS header cards, preserving requested column
  ordering. When header schema is unavailable but columns were requested,
  returns null-typed empty columns instead of `{}`. (`_table/read.py`)

- **`io.write()` header type: widen to `Header | dict[str, Any] | None`.**
  Removed `TODO(1.0)` and `type:ignore[arg-type]` in `_table/write.py`. The
  runtime already accepted dicts; only the type annotation was narrow.
  (`io.py`, `_io_engine/write_api.py`, `_table/write.py`)

- **Example runner: `REQUIRED` examples can no longer silently skip.**
  Only `OPTIONAL` examples (e.g. `example_polars.py`) may skip on missing deps.
  `REQUIRED` examples always surface failures. (`examples/test_examples.py`)

### Added

- `docs/cli.md`: `### verify` section (three labels, exit codes, fitsverify note);
  CLI cold-start / process-tax note.
- `docs/compatibility.md`: Python / PyTorch / Arrow / platform matrix.
- `scripts/clean_install_smoke.sh`: local wheel → fresh venv install smoke.
- `tests/test_http_probe_fixture.py`: Range HTTP replay for `probe`.
- HTTP probe JSON records include `"source": "http"` (matches `vos` probe).
- Tests: stretch `a<=0`, empty schema preservation, verify messaging contract,
  deprecation warnings, HTTP probe fixture.

### Benchmark evidence

- Multi-host benchmark results (from b1 same-day refresh, still current for rc1):
  `exhaustive_mps_20260717_040150`, `exhaustive_cpu_20260717_040146`,
  `exhaustive_cuda_20260717_042840`.
- Local release-suite (`20260717_212321`, Mac MPS, mmap matrix, `--no-gpu`):
  2,825 rows, 3 deficit rows, exit 0. No domain failures.

### Validation

848+ tests; mypy / ruff clean; docs integrity; examples runner REQUIRED green;
`bash scripts/clean_install_smoke.sh`; HTTP probe fixture.

## [1.0b1] — 2026-07-17

Beta freeze of the public FITS → tensor / dataframe story. Not a SemVer 1.0.0
API freeze (rc line followed for extended testing + blockers).

### Added

- `torchfits.table.read_torch` (tensor-column dataframe path) and
  `table.read_arrow` (synonym of `table.read`).
- Docs gallery: KaTeX math, transform before/after figures, CLI recipes,
  real-sample cache helpers (merged via docs gallery work).
- Release reviews: rendered docs, API adoption, deep code, real-data CLI vs
  astropy/fitsio/gnuastro/CFITSIO (FITSH skipped).

### Changed

- Docs teach FITS tables as dataframes while keeping the `torchfits.table`
  namespace; which-reader box demotes compatibility aliases.
- Landing / site_description: tensors and dataframes (columnar catalogs).

### Fixed

- `torchfits transform` on integer HDUs: promote to float before transform and
  write float outputs without reusing integer BITPIX headers.

## [0.9.3] — 2026-07-17

### Added

- `torchfits header --fitsort --keyword …` multi-file keyword table (same idea
  as qfits `dfits | fitsort`).
- Optional `vos:` / `vos://` probe when the `vos` package is installed.
- Invalid `--hdu` values exit with usage code 2 instead of a traceback.
- Lean `_repr_html_` on `TensorHDU`, `TableHDU`, and `TableHDURef` for notebooks.
- `torchfits convert --to png` Lupton RGB preview via stdlib PNG (no Pillow /
  NumPy). PPM removed.
- Table convert formats: **parquet**, **csv**, **tsv**, and **arrow** (Arrow
  IPC / Feather V2). Streaming writers for large catalogs (CSV/TSV: flat
  columns only).

### Changed

- `torchfits.transforms` is a package split by domain (`stretch`, `normalize`,
  `fits_meta`, `spectral`, `continuum`, `clip`) with the same public `__all__`.
- Transforms docs: not `nn.Module`; instance-local inverse state; Advanced notes
  for `BandMath`, `PhaseFold`, `AsymmetricLeastSquares`, `AlphaShapeContinuum`;
  invertibility + helpers tables.
- Parquet convert uses streaming `write_parquet(..., stream=True)` (out-of-core).
- Multi-host benchmark refresh (`exhaustive_mps_20260717_040150`,
  `exhaustive_cpu_20260717_040146`, `exhaustive_cuda_20260717_042840`): CUDA **0**
  deficits, CPU **1**, MPS **16**.
- `scripts/gpu-bootstrap.sh` pins `torch>=2.10,<2.11` so CANFAR cu128 installs
  do not pull PyTorch 2.11 and fail the ABI gate.

### Fixed

- Block CFITSIO `sh://` filenames (command injection via `/bin/sh`), extending
  the existing `|` checks.

## [0.9.2] — 2026-07-16

### Added

- **`torchfits` CLI** — MEF-aware shell tools: `info`, `header`, `verify`,
  `diff`, `stats`, `table`, `convert`, `copy`, `arith`, `cutout`, `compress`,
  `decompress`, `transform`, `probe`, `setkey`. JSON/JSONL output and stable
  exit codes. Guide: [`docs/cli.md`](cli.md).

### Changed

- **Public imports** — root is I/O + HDU only. Import transforms from
  `torchfits.transforms`. `torchfits.hdu` is a documented namespace.
- **Removed** `read_fast` and `read_image` (use `read` / `read_tensor`).
  Deleted the unused `_fastio` module.
- Table policy helpers (`can_use_*`, …) are no longer listed in `table.__all__`.

### Fixed

- Signed-byte (`BZERO=-128`) and unsigned smart device reads convert on the
  host then copy once to CUDA/MPS.
- `read_subset` / `SubsetReader` keep signed-byte and unsigned integer
  conventions as narrow dtypes (int8/uint16/uint32) instead of float-promoting
  every cutout.
- Automatic table `where=` with `mmap=True` uses native mmap-scan pushdown when
  safe; `mmap=False` reads then filters in Arrow/tensor space.
- CFITSIO `MINDIRECT` reset to 8640 so ~13 KB HCOMPRESS tiles use direct tile
  I/O.
- Multi-byte mmap image reads use NEON/SSSE3 endian convert for all sizes.
- Uncompressed BYTE_IMG reads use direct `pread` for mmap on and off.
- One-shot image reads use thin `cpp.read_full` instead of handle-cache
  scaffolding on the cold path.
- Repeated cutout benches use the persistent subset reader (open once).
- Deficit table: images any lag above ε; Arrow tables allow ≤1.05×; fitsio
  excluded from mmap-on peers. Linux CPU/CUDA strict-gate **0** deficits; Mac
  MPS **4** on `exhaustive_mps_20260717_000853`.

### Docs

- Site logo/favicon: `torchfits-logo.png`.
- README / benchmark run IDs aligned with [`docs/benchmarks.md`](evaluation.md).

## [0.9.1] - 2026-07-14

### Fixed

- Native wheel metadata now constrains PyTorch to the 2.10 ABI used to build
  the extension. Torchfits 0.9.0 incorrectly allowed newer incompatible
  libtorch releases, which could segfault during image or table conversion.
- Native builds and imports now reject mismatched PyTorch ABIs, and every CI
  build path installs the same PyTorch minor used by the release wheels.

## [0.9.0] - 2026-07-14

### Fixed

- Writing one FITS file no longer invalidates borrowed native handles for
  unrelated files. Native cache clearing now defers closing in-use handles,
  preventing a subsequent read from dereferencing a closed CFITSIO handle.
- Atomic table-column rewrites now close every managed `HDUList` borrower for
  the target path, so nested open contexts cannot retain an old inode and erase
  an earlier mutation.
- `write()` normalizes `os.PathLike` targets before native cache invalidation.
- Wheels no longer include the C++ build-source directory.
- Numeric tensor-to-Arrow conversion now shares the tensor's NumPy buffer
  instead of iterating through PyTorch storage one byte at a time.
- Automatic table predicates use the fast native full-read path followed by
  Arrow filtering; native row-wise pushdown remains available through the
  explicit `backend="cpp"` policy.

### Added

- **`read_polars()`** — one-call FITS-to-Polars convenience function. Calls `read()`
  with `include_fits_metadata=True`, converts via `pl.from_arrow(rechunk=False)`,
  and returns a `FITSPolarsFrame` wrapper that preserves FITS column metadata
  (TFORM, TUNIT, TDIM, TNULL, TSCAL, TZERO) alongside the `pl.DataFrame`.
  Delegates `__getattr__`, `__getitem__`, `__len__` to the wrapped DataFrame.
- **`scan_polars()`** — genuine streaming Polars path. Yields `pl.DataFrame` batches
  via `pl.from_arrow(batch, rechunk=False)` over `scan()`, without materializing
  the entire Arrow table. Unlike `to_polars_lazy()`, no full table is built.
- **`FITSPolarsFrame`** — lightweight dataclass wrapper around `pl.DataFrame` with
  `field_meta` and `table_meta` dicts for FITS metadata preservation.
- Transform masks now thread through FITS-aware normalization and clipping;
  spectral resampling uses torch-native interpolation with parity references for
  vectorized continuum, phase-folding, wavelet, and sigma-clipping paths.
- **CANFAR CUDA exhaustive (`exhaustive_cuda_0.9.0_20260714_065950`)** — 3,648
  normalized rows across the mmap on/off and CUDA matrix; 7 deficits, all at or
  below 1.439×, with no large-N deficit.

### Changed

- Removed the never-implemented `TensorHDU.stats()` and its empty native result
  from the supported `torchfits.cpp` inventory instead of inventing statistics
  semantics during the 0.8 API freeze.
- `ci-local` now runs its pre-build package-isolation checks against `src/`, so
  a clean Linux clone no longer depends on a pre-existing editable install.
- Native cache environment limits are validated before loading Torch or the
  extension module, preserving useful configuration errors in clean installs.
- Scoped extension-only visibility and semantic-interposition optimizations to
  `_C`; applying them directory-wide also changed vendored CFITSIO's C ABI and
  aborted Linux ASCII-table writes.
- Raw, unmapped image reads now support FITS `BITPIX=64` images as
  `torch.int64`, matching the mapped and scaled readers.
- GitHub workflows use the Node 24-based `actions/checkout@v5` and
  `actions/setup-python@v6`, and pin Apple Silicon testing to `macos-15`
  instead of following the rolling `macos-latest` migration.
- Removed the environment-dependent optional `torch_frame` inheritance from
  `TableHDU` and the `torchfits.hdu.TensorFrame` alias. FITS table columns stay
  as tensor/list mappings, Arrow is the interchange boundary, and Polars is the
  dataframe surface. Any legacy dataframe bridge remains outside torchfits.

- **`rechunk=False` default** on `to_polars()`, `to_polars_lazy()`, `scan_polars()`,
  `read_polars()`, and top-level `to_polars()`. Avoids Polars' unnecessary chunk
  concatenation when Arrow data is already single-chunk (the common case from
  `read()`). Pass `rechunk=True` explicitly to restore the old behavior.
- **`to_polars_lazy()` docstring** — clarified that it materializes the entire Arrow
  table eagerly before wrapping as `LazyFrame`. Users seeking true streaming should
  use `scan_polars()` instead.

### Removed

- **`"cpp_numpy"` table backend alias** — the deprecation alias introduced in
  0.7.0 is removed. Pass `backend="cpp"` instead of `"cpp_numpy"`. The
  `DeprecationWarning` is now a hard `ValueError`.
- **`should_skip_cpp_numpy_for_where`** — internal alias removed from
  `torchfits._table_engine`. Use `should_skip_cpp_for_where`.

## [0.7.0] - 2026-07-11

### Added

- **`FitsTableIterableDataset`** — constant-memory table streaming via `table.scan`
  with worker sharding by scan batch index.
- **`FitsCutoutDataset`** — map-style patch training from `(path, hdu, x, y, …)`
  cutout specs.
- **Zensical documentation site** — `zensical.toml`, `docs/index.md`, GitHub Pages
  workflow, and `pixi run docs-build` / `docs-serve`.
- **`migration_datasets.md`** — breaking-change guide for removed legacy datasets.
- **`transforms.__all__`** — explicit public transform catalog.
- **CI `release-gate` job** — upstream parity, docs contract, data, transforms,
  and security smokes on Python 3.13.
- **Lab benchmark refresh (`exhaustive_0.7.0_20260711_022156`)** — full exhaustive
  lab run (3516 rows, mmap matrix + MPS); CPU performance floor unchanged (core
  deficits ≤1.33×).
- **CANFAR CUDA exhaustive (`exhaustive_cuda_0.7.0_20260711_055635`)** — 3626 rows,
  11 deficits on staging GPU; artifacts archived to `vos:sfabbro/torchfits-gpu-bench/`.
- **CANFAR bench launcher** — headless GPU sessions on staging with VOS persistence
  via `vcp` (`scripts/launch_canfar_gpu_bench.sh`, `scripts/fetch_canfar_bench_vos.sh`).

### Changed

- **Torch-first `table.read` C++ path** — `backend="cpp"` reads via `read_fits_table_rows`
  / `TableReader.read_rows` (torch tensors) instead of the numpy hop; Arrow conversion
  stays at the PyArrow boundary only.
- **Table backend rename** — public backend `"cpp_numpy"` renamed to `"cpp"`; the old
  name still accepted with `DeprecationWarning`.
- **Legacy datasets removed** — `torchfits.FITSDataset` and
  `torchfits.IterableFITSDataset` deleted; use `torchfits.data` typed datasets.
- **`table.py` trim** — re-exports public API only (private `_` helpers no longer
  re-exported from `torchfits.table`).
- **Package description** — PyPI/README positioning for ML datasets + transforms.

### Removed

- **`src/torchfits/datasets.py`** — superseded by `torchfits.data`.

## [0.6.0] - 2026-07-09

### Changed

- **Unified C++ table chunk reads:** Refactored `_read_cpp_numpy_table` to clean up the 7-deep C++ dispatch fallback chain and `hasattr` checks, delegating directly to the modern C++ `TableReader` and `read_fits_table_rows_numpy` APIs. This successfully resolves Roadmap Track B1.
- **Version synchronization:** Unified package version triplet to `0.6.0` across `pyproject.toml`, `pixi.toml`, and package source.
- **Blocking mypy in CI** — the `mypy src/` step in GitHub Actions is now a hard gate (previously non-blocking via `|| echo`). All 103 type errors have been resolved across 18+ source files. Added `[[tool.mypy.overrides]]` in `pyproject.toml` for `pyarrow.compute` (`attr-defined`) and `pyarrow.*` (`ignore_missing_imports`).

## [0.6.0b2] - 2026-07-09

### Added

- **Predicate filter improvements (all sizes now use C++ pushdown):** The
  `predicate_filter` path delegates to C++ for all table sizes, eliminating the
  Python fallback for narrow tables.  The `read_policy.py` size threshold is
  removed — safe non-VLA tables always use C++ pushdown.  Narrow-table
  predicate_filter lag vs fitsio reduced from ~2.86× (smallest) to ≤1.07×.
- **Lightweight is_compressed check:** Compressed images use a fast O(1) header
  probe instead of opening and parsing the full HDU, reducing overhead on
  batched compressed-image reads.
- **Thread-safe caches:** CacheManager internal data structures use
  `std::shared_mutex` for concurrent reader access, safe under multi-worker
  DataLoader patterns without global GIL serialisation.
- **Parallel scan with sequential fallback:** The C++ mmap pushdown scan is now
  parallelised via `at::parallel_for` when `torch::get_num_threads() > 1`,
  with a zero-overhead sequential path when single-threaded.  Added
  `posix_madvise(POSIX_MADV_SEQUENTIAL)` to the filtered scan path for kernel
  prefetch hints.
- **Lab benchmark refresh (mmap-on+off, 0.6.0b2):** 2754 rows, **3 deficits**
  in `20260709_163739` — *down* from 0.6.0b1's 14 deficits and 0.5.0b4's 22
  deficits.  Remaining 3-deficit breakdown:
  - 3 fitstable (narrow): `predicate_filter` on `narrow_{10000,100000,1000000}`
    (1.07–1.25× behind fitsio; `narrow_1000` dropped below the deficit
    threshold).  The gap is now dominated by Python dispatch + Arrow
    conversion overhead, not the C++ scan itself (which reaches near-parity
    with fitsio at ~11.4 ms vs ~11.0 ms for 1 M rows).
  All compressed-image deficits eliminated.  The uint16/uint32 mmap-on
  regression that motivated 0.5.0b4's bswap+BZERO merge is no longer in
  the deficit table.
- **Multi-worker DataLoader coverage:** `tests/test_data.py` now exercises
  ``make_loader(..., num_workers=2)`` for both ``FitsImageDataset`` and
  ``FitsImageIterableDataset``.  Tests fork a subprocess to keep CFITSIO's
  threadpool away from pytest's own threadpool, and verify that every file is
  seen exactly once regardless of ``num_workers`` and shuffle seed.
- **End-to-end FITS round-trip coverage** in `tests/test_transforms_e2e.py`:
  - `TestEndToEndImageRoundTrip` — write / read / scale / inverse for INT16
    with custom BSCALE/BZERO, BZERO=32768 unsigned convention, and INT32 with
    rescaling.
  - `TestEndToEndTableRoundTrip` — FITS binary tables with TSCAL/TZERO use
    real on-disk encoding (via astropy), then ``FITSScaleColumns.from_header`` +
    ``TNullToNan.from_header`` round-trip is verified to within the storage
    precision.
  - `TestEndToEndFITSHeaderNormalize` — full int16 BZERO=32768 round-trip
    through the header-driven normaliser.
- **Release-gate now includes** `tests/test_data.py`, `tests/test_transforms.py`,
  and `tests/test_transforms_e2e.py`.  This closes the *torchfits.data
  documented with multi-worker test coverage* and *torchfits.transforms
  round-trip tests for scaled images and tables* gate items.
- **`AsymmetricLeastSquares(lam, p, max_iter, dim)`** — Eilers 2003 penalised
  baseline correction with asymmetric weights. Iteratively solves the Whittaker
  smoother `(W + λD^T D)z = Wy` with differential weighting (p above baseline,
  1-p below). Standard in Raman/NIR spectroscopy. D^T D penalty matrix built in
  float64 for numerical stability at large λ. Additive decomposition (invertible).
- **`AlphaShapeContinuum(half_window, iterations, dim)`** — Morphological closing
  (dilation→erosion) via `unfold` + max/min. Produces a guaranteed upper envelope
  (always ≥ signal). Practical approximation to the full alpha-shape algorithm
  (RASSINE). Additive decomposition (invertible).
- **`AsymmetricSigmaClip(n_low, n_high, dim)`** — Simple one-pass asymmetric
  sigma-clipping outlier rejection using `estimate_background` (median + MAD).
  Supports different lower/upper sigma thresholds; replaces outliers with per-group
  median. Lossy (no inverse).
- `_build_d2_matrix` internal helper for the n×n pentadiagonal second-difference
  penalty matrix D^T D used by the Whittaker smoother / AsLS.
- 27 new tests for the three transforms (201 transforms tests total, all passing).
- Example coverage for `AsymmetricLeastSquares`, `AlphaShapeContinuum`, and
  `AsymmetricSigmaClip` (later removed with the spectral/continuum hard-cut).
- All three transforms exported to the root package for direct
  `from torchfits import AsymmetricLeastSquares` access.
- Documentation for all three transforms in `docs/api.md` and `README.md`
  transform tables.

## [0.6.0b1] - 2026-07-08

### Removed

- Removed deprecated `read_large_table` function (use `stream_table` or `read_table` instead).
- **Custom WHERE AST evaluator runtime** (~120 lines) from `_where.py`: `_evaluate_cmp`,
  `_evaluate_in`, `_evaluate_between`, `_evaluate_isnull`, `_evaluate_where`, and the
  `evaluate_where` public alias. Replaced with `pyarrow.compute` native predicates via
  `_where_mask_for_table`. The parser, tokenizer, normalizers, and `where_columns_from_ast`
  stay for C++ pushdown path compatibility.
- **Compressed parallel decompression path** (~350 lines): `try_read_compressed_rows_parallel`,
  `compressed_parallel_enabled/min_pixels/min_rows_per_thread/max_threads/hcompress_enabled`
  helpers, `load_bswap` templates, `FitsHandleGuard` local class, `is_parallel_compressed_codec_cached`,
  `compressed_parallel_cache`, and `hardware_concurrency` dependency. CFITSIO's built-in decompression
  already covers this serially — the 2-thread cap meant the heuristic rarely activated.
- **Unused `read_rice_parallel`** (~320 lines) from `compression.cpp` — vendored Rice
  decompression, nanobind binding, and the entire `compression.cpp`/`compression.h` files.
  Dead after compressed parallel path removal.
- `bind_compression` from `bindings.cpp` — only bound `read_rice_parallel`.

### Changed

- **3→1 C++ read path merge:** Extracted a single `read_tensor_canonical()` in `fits_detail.h`
  and converted three read paths (`read_full_cached`, `read_full_nocache`, `FITSFile::read_tensor`)
  into thin wrappers, eliminating ~455 lines of duplication.
- **API naming consistency:** Renamed `read_image_canonical` → `read_tensor_canonical` and
  `FITSFile::read_image` → `FITSFile::read_tensor`, aligning C++ with the Python `read_tensor`/`write_tensor` API.
- **bswap+BZERO merge:** Merged the two-pass byte-swap and BZERO offset into a single `parallel_for`
  in the multi-byte mmap fast path. For unsigned images (uint16 with BZERO=32768, uint32 with
  BZERO=2147483648), `bswap + add` executes in one traversal instead of two.
- **Unsigned mmap fast path unlocked:** `_read_unsigned_image_if_needed` now defers to the C++
  path when `mmap=True`, letting `read_tensor_canonical` handle unsigned conventions natively
  (single-pass bswap+BZERO returning uint16/uint32 directly). Previously Python preempted C++
  by calling `read_full_raw` and doing a second offset pass — making the bswap+BZERO merge dead code.
  **uint32_2d: 8.3× faster (now beats fitsio); uint16_2d: 3.5× faster; 5 deficits eliminated.**
- **Vectorized string decode:** Replaced per-row Python `for` loops in `interop.py`
  (`to_pandas`, `to_arrow`), `table_hdu.py` (`get_string_column`, `to_fits`), and
  `table_hdu_ref.py` (`get_string_column`) with `np.char.decode()` + `np.char.rstrip()`
  for significant speedup on large string columns.
- **Deduplicated `fits_schema.py`:** `column_tnull_map()` delegates to `_iter_tfields_indexed()`
  instead of reimplementing the TTYPE/TNULL iteration loop.
- **Deduplicated unsigned dtype and TFORM parsing:** `_table/read.py` now delegates to
  `fits_schema.unsigned_column_dtypes_from_header()` and `fits_schema.iter_table_columns()`
  instead of reimplementing TZERO/unsigned detection and TTYPE/TFORM header walks.
- **Table schema fast path:** `table.schema()` skips data reads when `where=None`,
  inferring the Arrow schema directly from FITS TFORM header cards (≤1 header pass).
- **C++ source extraction:** Split `fits.cpp` (4552 lines) into `fits_detail.h`,
  `fits_file.h`/`.cpp`, `fits_rw.h`; split `table.cpp` (3432 lines) into
  `table_types.h`, `table_reader.h` (header-only), `table_mutation.h`/`.cpp`.
  Removed `extern "C"` linkage from table mutation functions to fix UB from
  C++ exceptions crossing C ABI boundaries. Removed dead declarations,
  unused types, stale comments, and double includes.
- **Merged cache stats:** `CacheManager.get_stats()` now pulls I/O engine metrics
  (`io_hits`, `io_misses`, `io_total_requests`) from the cache subsystem.
- **WHERE evaluator → Arrow compute:** `TableHDU.filter()` now builds a minimal Arrow
  table and delegates to `_where_mask_for_table` (pyarrow.compute native predicates)
  instead of running the old NumPy-based custom evaluator. The parser stays for
  C++ pushdown path compatibility.
- **Table read unification:** Extracted `_read_ranges_as_chunk` from `_read_cpp_numpy_table`
  into shared `_table/engine.py`, removing ~50 lines of duplicated code.
- **CI:** Added non-blocking `mypy src/` step to the GitHub Actions lint job.
- **Benchmark fairness fix:** fitsio is no longer unconditionally skipped — runs when
  `mmap=off` for fair buffered-read comparisons (449 fitsio OK rows in fits domain,
  180 in fitstable).
- `examples/example_image_dataset.py`: `optimize_for_dataset` + correct `pin_memory` when
  reading directly to CUDA.
- `scripts/run_exhaustive_bench_and_patch_docs.sh` skips rebuild when extension imports.

### Fixed

- Root I/O attributes now resolve to the actual public functions, preserving
  inspectable signatures, tracebacks, and identity while keeping bare
  `import torchfits` free of PyTorch, NumPy, Arrow, and the native extension.
- `torchfits.cpp` now has an explicit FITS-native `__all__`; future compiled
  symbols no longer become public accidentally. Direct attribute delegation is
  retained for pre-1.0 compatibility.
- Every lazy root export now has a matching `TYPE_CHECKING` declaration, so the
  shipped `py.typed` marker covers the complete documented root API.
- Removed the empty, misleading `cache` extra: adaptive cache sizing uses the
  standard library. Documentation now states that PyArrow is the core table
  runtime while Pandas, Polars, and DuckDB are optional.
- Runtime initialization no longer swallows native-load or invalid cache
  configuration errors and then marks the failed initialization as complete.
- Header-card write failures and HDU header-preservation failures are no longer
  silently ignored; callers now receive the native error instead of a
  successful return with lost metadata. A dead duplicate header helper was
  removed.
- Overwriting an existing FITS file is now transactional: the complete
  replacement is written beside the target and atomically installed only after
  success. Validation or native-write failures preserve the original bytes and
  file mode instead of deleting the user's file.
- HDU insert, replace, and delete operations use the same transactional rewrite
  rule, so a partial multi-HDU rewrite cannot replace the original file.
- Iterable HDU writes reject empty sequences, unsupported objects, header-only
  dictionaries, and non-tensor image payloads instead of silently emitting
  empty HDUs.
- Image datasets now route through the unified image reader, so their documented
  `mmap="auto"` policy works instead of reaching the bool-only `read_tensor`
  boundary. Remaining immutable column tuples are normalized at public list
  boundaries.
- `TableHDU` validates its trust boundary: non-mapping inputs and columns with
  inconsistent row counts fail immediately instead of creating an internally
  inconsistent table.
- `TableHDU.from_fits()` now uses the public `read_table()` pipeline instead of
  opening a separate native table/header path, keeping cache, validation, and
  runtime initialization behavior consistent with the rest of the package.
- Removed the duplicate `where` entry from the package root `__all__` contract.
- Scoped mypy's missing-import exceptions to optional dataframe integrations
  and the compiled extension, allowing real Python type errors to
  surface. Mypy now checks untyped function bodies and is a blocking local
  preflight and CI check; the resulting `TableHDURef` column-sequence mismatch
  was fixed at the Arrow boundary.
- Release wheels now run image and table round-trip tests against the installed
  artifact, and macOS arm64 wheels use the platform's real minimum deployment
  target (11.0). Platform documentation now matches the wheel matrix. Vendored
  CFITSIO remains statically linked but its development headers, archive, and
  CMake/pkg-config metadata are no longer copied into wheels.
- Multi-worker DataLoader tests now use a real `__main__` guard, matching the
  macOS `spawn` contract instead of recursively creating workers from
  `python -c`; timeout failures preserve worker stderr for diagnosis.
- **Vectorized NULL evaluation:** `_where.py` replaced Python-loop `np.array([v is None for v in val])`
  with vectorized `(val == None)` for element-wise null checks.
- Fixed unused imports in `tests/test_cache_config.py`.
- **Security:** Block CFITSIO pipe injection bypass via leading `!` prefix (`!|command`) in
  `check_fits_filename_security`; also enforced on unified cache open path.
- GPU `scale_on_device` preserves narrow integer H2D for FITS signed-byte (int8) and
  unsigned uint16/uint32 conventions instead of promoting through float32 or int64 on CPU.

### Added

- **Header:** O(N) construction for large dict inputs via keyed fast-path in `_set_card`
  (2000 keys ~0.002s locally vs ~2.5s pre-fix).
- **Jupyter:** Scrollable, sticky-header HTML repr for `Header` and `HDUList`.
- `tests/test_scale_on_device.py` — signed-byte, unsigned, and fitsio parity checks.
- Release gate includes `test_scale_on_device.py`.
- `.cursor/skills/release-api-freeze-review/` — pre-tag API/feature freeze review workflow.
- **`_table/engine.py`** — shared C++ table read dispatch module with extracted
  `_read_ranges_as_chunk` helper (de-duplicated from `_read_cpp_numpy_table`).

### Performance notes

- Local `bench_ml_loader.py` diagnostic (30×512² float32, CPU, 2 epochs): Rice-compressed
  **1.12×** vs fitsio; uncompressed within ~4% (tune handle cache for your file count).
- Lab exhaustive refresh (`exhaustive_mmap_0.5.0b4_20260630_162835`, H100 MIG): **3626 rows**,
  **13 deficits** (down from 22). Integer CUDA gaps closed; remaining are marginal int8 (≤1.2×)
  and cold `large_uint32_2d` CPU vs astropy (~1.5×).
- User-profile refresh (`unsigned_mmap_fix_20260708`, CPU, mmap=on): **1,377 rows**,
  **25 deficits**. `torchfits_specialized` uint32_2d now beats fitsio (was 5–10× behind);
  uint16_2d at ~1.6× vs fitsio (was ~5×). Remaining deficits dominated by medium-size
  unsigned reads and compressed HCOMPRESS.
  Torchfits dominates table I/O (886×–2,318× vs astropy), image reads (7.92× vs astropy,
  1.76× vs fitsio on large float32), and repeated cutouts (17× vs astropy, 1.09× vs fitsio).

## [0.5.0b4] - 2026-06-30

### Changed

- Centralized FITS binary-table header parsing in `fits_schema` (TFORM/VLA/string/bit/unsigned).
- `table.read` no longer recurses for `where=`; strategy lives in `_table_engine.read_policy`.
- Table C++ handle caches moved to `_table.cache`; I/O cache invalidation no longer depends on
  importing `torchfits.table`.
- README highlights 0.5.0 features and published benchmark speedups; API docs document table
  backends and `where=` tuning environment variables.

### Added

- Unit tests for `fits_schema`, table where-read policy, and runnable example scripts.
- Public `torchfits.table.TABLE_BACKENDS` constant.
- `pixi run release-gate` task matching the release checklist parity/docs/examples gates.

## [0.5.0b3] - 2026-06-30

### Changed

- Refocused torchfits as a FITS I/O package: images, HDUs, headers, checksums,
  compression, FITS tables, caching, and table interop.
- Removed stale public claims that torchfits owns WCS, sphere geometry, HEALPix,
  sky-domain simulation, or training pipelines. Those domains belong outside
  torchfits.
- Added a roadmap and compatibility matrix that distinguish supported, partial,
  unsupported, and out-of-scope behavior.
- Replaced broad parity claims with test-backed parity tiers for common fitsio,
  Astropy, and selected CFITSIO-backed workflows.

### Added

- Extended benchmark matrix: native **uint16/uint32** 2D image fixtures, **typed**
  binary tables (BIT/complex/string columns), and **ASCII** table fixtures.
- `bench_all.py --mmap-matrix` runs mmap-on and mmap-off passes in one CSV so the
  I/O transport table can populate both `disk→CPU` and `disk→RAM→CPU` (plus GPU
  `disk→CPU→GPU` / `disk→RAM→GPU` when CUDA/MPS is available).
- `scripts/run_exhaustive_bench_and_patch_docs.sh` for lab-profile `bench-all` on
  CUDA/MPS hardware with automatic `docs/benchmarks.md` refresh.
- Lab CUDA benchmark snapshot `exhaustive_mmap_0.5.0b3_20260630_063118` (3474 rows,
  mmap on+off matrix, 720 GPU transport rows on H100).
- `docs/parity.md` for the public compatibility matrix.
- Astropy upstream smoke coverage for common image, HDU, compressed-image,
  table, ASCII table, VLA, complex column, and scaled-image workflows.
- Documentation integrity checks for stale WCS/sphere/HEALPix ownership claims.
- Supported-status promotion for in-place mmap table updates on COMPLEX
  (`1C`/`1M`), BIT (`8X`), and fixed-width STRING (`12A`-style) columns.
  `torchfits.table.update_rows(..., mmap=True)` now writes these column
  types correctly on disk. Verified via raw byte inspection and an astropy
  upstream-reader roundtrip. VLA columns remain explicitly unsupported in the mmap
  fast path by design.
- Astropy and fitsio upstream smoke coverage that exercises the
  COMPLEX / BIT / fixed-width STRING mmap-update parity shift,
  including right-padding to the declared column width and verification
  vs the upstream readers. The 8A-string assertion falls back to
  astropy because the local fitsio upstream misdecodes updated `8A`
  rows (the on-disk bytes are bit-exact to the expected layout; this
  is an upstream-reader limitation, not a torchfits writer bug).
- `tests/test_astropy_upstream_smoke.py::test_astropy_compimage_compression_variants_match_torchfits`
  exercising additional `astropy.io.fits.CompImageHDU` compression
  variants (RICE / HCOMPRESS / PLIO) round-tripped against torchfits.

### Fixed

- API docs and install guide now reference `torchfits.cache` for cache tuning
  (`configure_for_environment`, `get_cache_stats`, `clear_cache`) and the root
  I/O helpers `get_cache_performance` / `clear_file_cache` where appropriate.
- Roadmap mmap limitations updated to match the parity matrix (BIT and
  fixed-width STRING mmap updates are supported; VLA and scaled columns remain
  partial).

### Removed

- Dataset/training helper namespace from the torchfits package contract.

## [0.5.0b2] - 2026-06-30

### Fixed

- Patched `fitstable` specialised column projection and row slicing benchmark errors due to invalid `policy` argument.
- Cleaned up C++ build flags in `bench-gpu` to remove strict CUDA and Torch pins.
- Reviewed C++ codebase for potential memory leaks, redundant hardware heuristics, and API bounds.

### Added

- Restored core FITS benchmarks from v0.3.2: ML DataLoader performance (`bench_ml_loader.py`) and GPU Memory usage/leak validator (`bench_gpu_memory.py`).
- Added exhaustive progress print logging during benchmark execution.
- Added persistent cutout / multi-cutout repeated read benchmarks (`SubsetReader` / `open_subset_reader`) for both CPU and GPU.
- Added `read_tensor` for reading N-dimensional arrays (1D spectra, 2D images, 3D cubes, xD arrays) directly to a single PyTorch `Tensor`.
- Added `write_tensor` as the specialized PyTorch-native writer for writing single PyTorch `Tensor`s directly to FITS files.

### Deprecated

- Deprecated `read_image` in favor of the more general and PyTorch-native `read_tensor`.

## [0.5.0b1] - 2026-06-29

### Changed

- Repository home: `github.com/astroai/torchfits`.
- Default development Python is **3.13** (pixi); supported install range remains **3.10+**.
- Development Status classifier promoted to **Beta**.
- Removed obsolete diagnostic benchmarks, scratch scripts, and legacy HEALPix/WCS artifacts.
- CI rewritten: ruff-only lint, multi-OS/Python test matrix, CFITSIO vendoring via `extern/VERSIONS.txt`.
- Wheel builds: portable flags (no `-march=native`), `cp310`–`cp313` on macOS and Linux.

### Added

- GPU I/O transport benchmark rows (`bench_gpu_transports.py`) with **MPS** on Apple Silicon and **CUDA** on Linux.
- `pixi run bench-mps` for Apple Silicon accelerator benchmarks.
- Automated benchmark report workflow (`.github/workflows/bench-report.yml`).
- `scripts/render_bench_deficits.py` for documenting performance deficits without fixing them.

### Fixed

- Table mutations now invalidate FITS path caches via internal `io` helper (fixes `torchfits._invalidate_path_caches` AttributeError).

## Earlier releases

Earlier 0.1.x through 0.3.x releases included broader experimental astronomy
domains. The current package contract is FITS I/O only; consult the current
README, API reference, roadmap, and parity matrix for supported behavior.

[0.1.0]: https://github.com/astroai/torchfits/releases/tag/v0.1.0
[0.1.1]: https://github.com/astroai/torchfits/releases/tag/v0.1.1
[0.2.0]: https://github.com/astroai/torchfits/releases/tag/v0.2.0
[0.2.1]: https://github.com/astroai/torchfits/releases/tag/v0.2.1
[0.3.0]: https://github.com/astroai/torchfits/releases/tag/v0.3.0
[0.3.1]: https://github.com/astroai/torchfits/releases/tag/v0.3.1
[Unreleased]: https://github.com/astroai/torchfits/compare/v1.4.0rc2...HEAD
[1.4.0rc2]: https://github.com/astroai/torchfits/compare/v1.3.3...v1.4.0rc2
[1.4.0rc1]: https://github.com/astroai/torchfits/compare/v1.3.3...v1.4.0rc1
[1.3.3]: https://github.com/astroai/torchfits/compare/v1.3.2...v1.3.3
[1.3.3rc1]: https://github.com/astroai/torchfits/compare/v1.3.2...v1.3.3rc1
[1.3.2]: https://github.com/astroai/torchfits/compare/v1.3.1...v1.3.2
[1.3.2rc1]: https://github.com/astroai/torchfits/compare/v1.3.1...v1.3.2rc1
[1.3.1]: https://github.com/astroai/torchfits/compare/v1.3.0...v1.3.1
[1.3.1rc3]: https://github.com/astroai/torchfits/compare/v1.3.0...v1.3.1rc3
[1.3.1rc2]: https://github.com/astroai/torchfits/compare/v1.3.0...v1.3.1rc2
[1.3.1rc1]: https://github.com/astroai/torchfits/compare/v1.3.0...v1.3.1rc1
[1.3.0]: https://github.com/astroai/torchfits/compare/v1.2.3...v1.3.0
[1.2.3]: https://github.com/astroai/torchfits/compare/v1.2.2...v1.2.3
[1.2.2]: https://github.com/astroai/torchfits/compare/v1.2.0...v1.2.2
[1.2.0]: https://github.com/astroai/torchfits/compare/v1.1.3...v1.2.0
[1.2.0rc1]: https://github.com/astroai/torchfits/compare/v1.1.3...v1.2.0rc1
[1.1.3]: https://github.com/astroai/torchfits/compare/v1.1.1...v1.1.3
[1.1.1]: https://github.com/astroai/torchfits/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/astroai/torchfits/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/astroai/torchfits/compare/v1.0.0rc5...v1.0.0
[1.0.0rc5]: https://github.com/astroai/torchfits/compare/v1.0.0rc4...v1.0.0rc5
[1.0.0rc4]: https://github.com/astroai/torchfits/compare/v1.0.0rc3...v1.0.0rc4
[1.0.0rc3]: https://github.com/astroai/torchfits/compare/v1.0.0rc2...v1.0.0rc3
[1.0.0rc2]: https://github.com/astroai/torchfits/compare/v1.0.0rc1...v1.0.0rc2
[1.0.0rc1]: https://github.com/astroai/torchfits/releases/tag/v1.0.0rc1
[1.0b1]: https://github.com/astroai/torchfits/releases/tag/v1.0b1
[0.9.0]: https://github.com/astroai/torchfits/compare/v0.7.0...v0.9.0
[0.7.0]: https://github.com/astroai/torchfits/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/astroai/torchfits/releases/tag/v0.6.0
[0.6.0b1]: https://github.com/astroai/torchfits/releases/tag/v0.6.0b1
[0.5.0b3]: https://github.com/astroai/torchfits/releases/tag/v0.5.0b3
[0.5.0b2]: https://github.com/astroai/torchfits/releases/tag/v0.5.0b2
[0.5.0b1]: https://github.com/astroai/torchfits/releases/tag/v0.5.0b1
[0.3.2]: https://github.com/astroai/torchfits/releases/tag/v0.3.2
