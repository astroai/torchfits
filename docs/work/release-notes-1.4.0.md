<!--
Draft user-facing notes for 1.4.0 (temporary; lives in docs/work/, deleted in
the commit that tags 1.4.0). At release time:
`pixi run changelog-release -- 1.4.0`, paste "Highlights", "Behaviour
changes" and "Upgrade notes" at the top of the stamped section of
docs/changelog.md (the shape 1.3.2rc1 / 1.3.3rc1 use), and use the whole
draft as the GitHub Release body (docs/release.md section 10). Numbers are
from a shared 4-core Linux host unless a line says otherwise; the harness
scorecard is the reference for comparisons.
-->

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
