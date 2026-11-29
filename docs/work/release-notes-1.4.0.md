<!--
Draft user-facing notes for 1.4.0 (temporary; lives in docs/work/, deleted in
the commit that tags 1.4.0). Extend it as each milestone of
docs/work/1.4.0-best-in-class.md lands. At release time:
`pixi run changelog-release -- 1.4.0`, paste "Highlights" and "Behaviour
changes" at the top of the stamped section of docs/changelog.md (the shape
1.3.2rc1 / 1.3.3rc1 use), and use the whole draft as the GitHub Release body
(docs/release.md section 10).
-->

### Highlights

Write tables larger than memory, filter them without PyTorch, train on them
without loading them, and compress images with fpack's controls.

- **Streaming table writes.** `torchfits.table.writer()` writes a FITS table
  one batch at a time and publishes it atomically on close; `table.write`
  takes a stream of batches (a `RecordBatchReader`, a generator, Parquet
  `iter_batches()`) the same way, and `torchfits convert --to fits` streams
  through it.

  ```python
  import pyarrow.parquet as pq
  import torchfits

  batches = pq.ParquetFile("huge.parquet").iter_batches(batch_size=100_000)
  torchfits.table.write("huge.fits", batches)

  with torchfits.table.writer("bright.fits", extname="BRIGHT") as w:
      for batch in torchfits.table.scan("huge.fits", where="MAG < 18"):
          w.write(batch)
  ```

- **Native `where=` without PyTorch.** `table.read`, `table.scan`,
  `table.scan_torch(where=...)` (new) and the table datasets evaluate a
  conjunction of numeric comparisons natively, one row window at a time, and
  gather only the matching rows. Arrow reads never import PyTorch.
- **Lazy map-style tables.** `FitsTableDataset(path, lazy=True)` reads cached
  row blocks on index (`block_rows=`, `cache_blocks=`) instead of the whole
  table up front: shuffled training on a catalog that does not fit in memory.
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

- **N-D table cells.** A `(N, d1, d2, ...)` column is written with `TDIM`;
  `shape_cells=True` reads such columns back with their cell shape (tensors,
  nested Arrow lists, Polars `Array`).
- **Typed column errors.** `torchfits.UnknownColumnError` and
  `torchfits.ColumnExistsError` (both `KeyError` and `ValueError`).
- **Faster buffered reads.** `mmap=False` column projections read the table
  in parallel tiles.
- **Loader to device.** `make_loader(ds, device="cuda")` yields batches
  already on the GPU: pinned host batches, `non_blocking` copies on a side
  stream one step ahead of the model, and `device_transform=` to run batched
  transforms on the copy. `pad=True` pads variable-length spectra and cutouts
  with a validity mask, `bucket_by=` batches equal shapes without padding, and
  `seed=` makes the shuffle and worker seeds replay exactly.

  ```python
  from torchfits.data import FitsSpectrumDataset, make_loader

  loader = make_loader(
      FitsSpectrumDataset(paths), batch_size=64, pad=True, seed=0, device="cuda"
  )
  ```

- **Faster small reads.** A repeated `torchfits.read()` of the same small
  image (by index, by `EXTNAME`, or a list of HDUs) skips straight to the
  native read: about 12 µs for a 10×10 image, was about 27 µs, where
  `fitsio.read` takes about 22 µs. Dataset items read flux and companion HDUs
  in one call (a FLUX/IVAR/MASK spectrum item is about 5× faster), and a
  `FitsTableDataset` batch is gathered per column (about 25× faster).
- **"GPU never idle" benchmark.** `examples/bench_training_loop.py` times a
  training step fed by `make_loader(device=...)` against a perfect in-memory
  loader on four reference workloads (cutouts/ResNet-18, MEF tiles/U-Net,
  spectra/1-D CNN, catalog `where=`/MLP).
- **Faster writes.** Uncompressed image and table writes no longer go
  through CFITSIO's per-column, 28.8 kB-chunk path: images are written
  big-endian in ~1 MiB chunks, fixed-width table columns row-packed, header
  cards and `checksum=True` stamped in the same handle, and an overwrite
  swaps the new file in instead of renaming over the old one (which made
  ext4 flush it). Against 1.3.3 on Linux: a 1024x1024 `float32` overwrite
  5.8 -> 1.3 ms (fitsio 3.0), with 50 header keys 10 -> 1.7 ms, with
  `checksum=True` 7.8 -> 2.8 ms; a 1e6-row table of numbers 66-80 -> 6-8 ms
  and with string and vector columns ~450 -> ~26 ms (fitsio ~230 and ~410).
  Files are byte-identical to before. Set `TORCHFITS_FSYNC=1` to make each
  write durable against a power loss (`fsync` of the file and its
  directory); without it, as in 1.3, a write is atomic but not synced.
- **Parallel tile compression.** Reads of RICE, GZIP, PLIO and HCOMPRESS
  images (full and large cutouts) decode their tiles on several threads, and
  compressed writes (`write(compress=...)`, `torchfits compress`) encode them
  on several threads: on 4 cores a 4096x4096 RICE `int16` read takes 38 ms
  (was 115 ms; fitsio 246 ms) and a `float32` RICE write 195 ms (was 611 ms;
  fitsio 1007 ms). Pixels are identical and compressed files byte-identical
  to a one-thread run for a fixed `dither_seed`. `torchfits compress -j N`
  now sets the thread count; `TORCHFITS_NUM_THREADS` caps it everywhere.
  HCOMPRESS gains little (CFITSIO's coder holds a global lock).
- **Correctness.** A sweep of silent-wrong-result and partial-output bugs:
  NaN pixels survive quantized compression, repeated `TTYPE` names no longer
  drop columns, every CLI output is written atomically, 64-bit `arith` is
  exact, `verify` catches truncated files.

- **Batched, device-resident transforms.** Every transform takes a
  `(B, C, H, W)` batch — statistics per image and band — on CPU, CUDA or MPS
  with no per-sample loop and no host synchronisation, so a pipeline runs on
  the GPU right after the copy; `rgb()` takes batches too. Robust statistics
  are much faster: images above 131,072 pixels take their median, MAD and
  percentiles from a seeded stratified subsample (`exact=True` for the
  full-frame value), `MeshBackgroundSubtract` estimates every tile of every
  image in one pass, and IRAF zscale samples without sorting the frame. On
  8 × 2048 × 2048 `float32` (CPU) the mesh background is ~30× faster and the
  robust normalizers 4–9×, all within documented tolerances of astropy and
  photutils.

  ```python
  from torchfits.transforms import ArcsinhStretch, Compose, RobustNormalize

  pipeline = Compose([ArcsinhStretch(a=0.1), RobustNormalize()])
  x = pipeline(batch.to("cuda", non_blocking=True))  # (B, C, H, W)
  ```

- **Variable-length heaps past 2 GiB.** Table writers switch a
  variable-length column to 64-bit `Q` heap descriptors when its heap passes
  2^31 - 1 bytes: `table.write`, the streaming `table.writer()`,
  `append_rows` / `insert_rows` / `update_rows` (which widen an existing `P`
  table in place) and `insert_column` / `replace_column`. 1.3 stopped with a
  CFITSIO overflow error. A `schema=` `1QJ` format asks for `Q` up front.

- **Faster variable-length columns.** The heap is read in a few large reads
  and split into rows natively, instead of one CFITSIO call per row; Arrow
  reads build their list arrays from the flat values, `read_torch` row
  tensors are views of one buffer, and `device=` moves a column's values in
  one transfer. Reading a 1e5-row table with a `PJ` column: `table.read`
  ~55 -> ~3 ms, `read_torch` ~145 -> ~63 ms (fitsio ~113 ms, astropy
  ~550 ms).

- **Native `read_torch(where=)`.** A conjunction of integer and float
  comparisons now runs in the native scan, one row window at a time,
  gathering only the matching rows, with the same rows and dtypes as the
  torch evaluator (TNULL, unsigned and signed-byte columns, float literals
  on integer columns); scaled, logical and VLA columns keep the torch
  evaluator. The scan itself runs in parallel blocks. On a 10M-row,
  300 MB table: a 0.1 % selection of every column 117 -> 26 ms (peak
  +78 -> +2 MB over the result), of one column 59 -> 19 ms, a 50 % selection
  of every column 406 -> 287 ms. VLA output columns are split into row
  tensors only for the matching rows.

Runnable examples for each feature:
`example_table_streaming_write.py`, `example_table_where_streaming.py`,
`example_lazy_table_dataset.py`, `example_fpack_compression.py`,
`example_tdim_cells.py`, `example_decode_errors.py`.

### Behaviour changes

- `TORCHFITS_VLA_HEAP_PREAD` is gone: the bulk heap read it enabled for
  contiguous heaps is now the only VLA read path, for every heap layout.

- **Breaking: string columns decode strictly.** A byte the encoding cannot
  decode raises `UnicodeDecodeError` naming the column, on every read path
  and in `where=` string comparisons. 1.3 dropped such bytes silently. Pass
  `encoding="latin-1"` (or the file's real encoding), or
  `decode_errors="ignore"` for the old result (`"replace"` keeps U+FFFD).
- A repeated `TTYPE` column is named `COL<n>` on every read path.
- `num_rows` raises on a malformed `NAXIS2` instead of returning 0.
- A read never pairs one file version's cached shape, dtype, scaling or
  `EXTNAME` index with another version's bytes: a file rewritten in place (or
  replaced, or changed through a hard link) is read as the new file at once,
  not after the 1 s metadata validation window, and the read cache never
  serves a result read from a file version the path no longer names.
- `append_rows` / `insert_rows` fill an omitted float column with NaN (was 0).
- Quantized float compression keeps NaN pixels (1.3 wrote garbage values).
- `fits_collate_fn` raises `ValueError` (not `RuntimeError`) for a ragged
  batch, naming the field and suggesting `pad=True`; it now collates
  `Payload` samples and payload dicts with `state` / `meta`.
- CLI: atomic outputs; `convert --to fits` keeps the stored table layout and
  cards; exact, saturating 64-bit `arith` (a NaN into an integer image is exit
  2); `BUNIT` / `DATAMIN` / `DATAMAX` dropped or checked when stale; `verify`
  exits 3 on a truncated file; strict-JSON `table` previews.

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
  hid a directory under a temp name. Temp files a killed writer left
  behind (`.<name>.<16 hex>.tmp.fits`) are removed by the next write into
  that directory once they are a day old.

- Transforms: robust statistics of images above 131,072 pixels are sampled
  by default (`exact=True` restores full-frame values); `float16` /
  `bfloat16` input keeps its dtype through every transform; `FITSHeaderScale`
  honours `mask=` on bare tensors.

The full list, with what to change, is in
[Compatibility → Upgrading from 1.3](https://astroai.github.io/torchfits/compatibility/#upgrading-from-13).
