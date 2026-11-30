# API Reference

Complete Python API reference for `torchfits` — covering tensor image I/O, tabular catalog dataframes, multi-extension files, headers, PyTorch dataset loaders, and astronomical stretch transforms.

For step-by-step code tutorials, see [Python Workflows](python-workflows.md) and [Astronomical Examples](examples.md).

---

## Which reader?

| Goal | Call | Returns | mmap default |
|---|---|---|---|
| Image / cube / spectrum | `read_tensor(path, hdu=0)` | `torch.Tensor` | `True` |
| Catalog as Arrow | `table.read(path, hdu=1, where=…)` | `pyarrow.Table` | `True` |
| Columns as tensors | `table.read_torch(path, hdu=1)` | scalar columns as tensors; VLA columns use list/tuple values | `"auto"` |
| Polars | `table.read_polars(path, hdu=1)` | `FITSPolarsFrame` wrapper | (via `table.read`) |

`table.read_arrow` is an alias for `table.read`.

**Caches.** Clear in-process I/O metadata with `clear_file_cache()` /
`get_cache_performance()`. Wipe everything (in-process + disk roots) with
`clear_all_caches()`. Disk roots and dataset sizing live under
`torchfits.cache`. See [Core I/O → Cache Utilities](api-core-io.md#cache-utilities).

---

## Quick Paths

### Images and Files

| Goal | Entry point | Reference |
|---|---|---|
| Read N-D array as tensor | `read_tensor(path, hdu=0, device="cpu", mmap=True)` | [Core I/O](api-core-io.md#read_tensor) |
| Read image or table (auto-detect) | `read(path, hdu=None, return_header=False)` | [Core I/O](api-core-io.md#read) |
| Rectangular cutout | `read_subset(path, hdu, x1, y1, x2, y2)` | [Core I/O](api-core-io.md#read_subset) |
| Repeated cutouts from one file | `open_subset_reader(path, hdu=0)` | [Core I/O](api-core-io.md#open_subset_reader) |
| Repeated table column reads | `open_table_reader(path, hdu=1)` | [Core I/O](api-core-io.md#open_table_reader) |
| Multiple HDUs at once | `read_hdus(path, hdus=[0, 1, 2])` | [Core I/O](api-core-io.md#read_hdus) |
| Write a tensor | `write_tensor(path, tensor, ..., quantize=None)` | [Core I/O](api-core-io.md#write_tensor) |
| Read header only | `read_header(path, hdu=0)` | [Core I/O](api-core-io.md#read_header) |
| Table row count (skinny) | `read_nrows(path, hdu=1)` | [Core I/O](api-core-io.md#read_nrows) |
| Selected header keys (skinny) | `read_keys(path, keys, hdu=0)` | [Core I/O](api-core-io.md#read_keys) |
| Image BITPIX+shape (skinny) | `read_shape(path, hdu=0)` | [Core I/O](api-core-io.md#read_shape) |
| HDU type / count (skinny) | `read_hdu_type` / `read_num_hdus` | [Core I/O](api-core-io.md#skinny-hdu-type-count-extname) |
| EXTNAME of an HDU (skinny) | `read_extname(path, hdu=0)` | [Core I/O](api-core-io.md#skinny-hdu-type-count-extname) |
| Table colnames / info (skinny) | `read_colnames` / `read_table_info` | [Core I/O](api-core-io.md#skinny-colnames-table-info) |
| Multi-HDU context manager | `open(path, mode="r")` | [Core I/O](api-core-io.md#open) |
| Batch-read many files | `read_batch(file_paths, hdu=0)` | [Core I/O](api-core-io.md#read_batch) |
| Inspect a batch before reading | `read_batch_info(file_paths)` | [Core I/O](api-core-io.md#read_batch_info) |
| Write images, tables, or HDU lists | `write(path, data, overwrite=False)` | [Core I/O](api-core-io.md#write) |
| Write an image larger than memory | `image.writer(path, shape, dtype)` | [Core I/O](api-core-io.md#imagewriter) |
| Update a box of an image in place | `write_subset(path, data, start, hdu=0)` | [Core I/O](api-core-io.md#write_subset) |
| Insert an HDU | `insert_hdu(path, data, index=1)` | [Core I/O](api-core-io.md#hdu-mutation) |
| Replace an HDU | `replace_hdu(path, hdu, data)` | [Core I/O](api-core-io.md#hdu-mutation) |
| Delete an HDU | `delete_hdu(path, hdu)` | [Core I/O](api-core-io.md#hdu-mutation) |
| Edit header keywords in place | `update_header(path, {"KEY": value}, hdu=0)` | [Core I/O](api-core-io.md#update_header) |
| Write FITS checksums | `write_checksums(path, hdu=0)` | [Core I/O](api-core-io.md#checksums) |
| Verify FITS checksums | `verify_checksums(path, hdu=0)` | [Core I/O](api-core-io.md#checksums) |

### Tables as dataframes

| Goal | Entry point | Reference |
|---|---|---|
| Read dataframe (Arrow) | `table.read(path, hdu=1, columns=None, where=None)` | [Tables](api-tables.md#tableread) |
| Stream dataframe batches | `table.scan(path, hdu=1, batch_size=65536)` | [Tables](api-tables.md#tablescan) |
| Dataframe columns as tensors | `table.read_torch(path, hdu=1, columns=None)` | [Tables](api-tables.md#tableread_torch) |
| Stream tensor-column chunks | `table.scan_torch(path, hdu=1, batch_size=65536, where=None)` | [Tables](api-tables.md#tablescan_torch) |
| Write a table | `table.write(path, data, overwrite=False)` | [Tables](api-tables.md#tablewrite) |
| Convert a table to Parquet / CSV / Arrow / VOTable | `table.write_parquet(dest, path)` / `write_csv` / `write_ipc` / `write_votable` | [Tables](api-tables.md#convert-to-parquet-csv-or-arrow) |
| Stream batches into a new table | `table.writer(path)` / `table.write(path, batches)` | [Tables](api-tables.md#tablewriter) |
| N-D cells (`TDIM`) | `table.read_torch(path, shape_cells=True)` | [Tables](api-tables.md#n-d-cells-tdim) |
| Astropy Table | `table.read_astropy(path, hdu=1)` | [Tables](api-tables.md#astropy) |
| Native Polars dataframe | `table.read_polars(path, hdu=1)` | [Tables](api-tables.md#polars) |
| Streaming Polars batches | `table.scan_polars(path, hdu=1)` | [Tables](api-tables.md#polars) |
| DuckDB SQL | `table.duckdb_query(path, sql, hdu=1)` | [Tables](api-tables.md#duckdb) |
| FITS time columns as timestamps | `table.read(path, time_columns=True)` | [Tables](api-tables.md#time-columns) |
| Members of a grouping table | `table.group_members(path)` | [Tables](api-tables.md#grouping-tables) |

Destination-qualified spelling of `table.read` (same object): `table.read_arrow`.

| Goal | Entry point | Reference |
|---|---|---|
| Interop: Astropy | `to_astropy(table_dict, decode_bytes=False)` | [Tables](api-tables.md#astropy) |
| Interop: Polars | `to_polars(table_dict, decode_bytes=False)` | [Tables](api-tables.md#polars) |
| Interop: Arrow | `to_arrow(table_dict, decode_bytes=False)` | [Tables](api-tables.md#arrow-and-pandas) |
| Interop: pandas | `to_pandas(table_dict, decode_bytes=False)` | [Tables](api-tables.md#arrow-and-pandas) |

### Cache

| Goal | Entry point | Reference |
|---|---|---|
| Reset in-process + disk caches | `clear_all_caches()` | [Core I/O](api-core-io.md#cache-utilities) |
| Evict one file's cached state | `clear_file_cache(data=True, ..., cpp=True)` | [Core I/O](api-core-io.md#cache-utilities) |
| Cache hit / eviction counters | `get_cache_performance()` | [Core I/O](api-core-io.md#cache-utilities) |
| Stage remote / shared-filesystem files to local disk | `stage(sources, to=None, workers=32)` | [Remote](api-remote.md#stage) |
| Cache budget, node-local tier, offline mode | `cache.set_cache_policy(max_bytes=..., offline=...)` | [Remote](api-remote.md#budget-pinning-offline) |


### Datasets and loaders

Start with [Quick start](quickstart.md) for a first read, then use raw I/O
until you need shuffling, workers, or epochs — see [Data module](api-data.md)
and [Transforms](api-transforms.md). Runnable scripts are indexed in
[Examples](examples.md).

| Goal | Entry point | Reference |
|---|---|---|
| General N-D image, map-style | `FitsTensorDataset(paths, hdu=0, label_key=None)` | [Data](api-data.md#fitstensordataset) |
| General N-D image, iterable (multi-worker) | `FitsTensorIterableDataset(paths, shuffle=False)` | [Data](api-data.md#fitstensoriterabledataset) |
| 2D image peer | `FitsImageDataset(paths, hdu=0)` | [Data](api-data.md#fitsimagedataset-fitscubedataset) |
| 2D image iterable peer | `FitsImageIterableDataset(paths, shuffle=False)` | [Data](api-data.md#fitstensoriterabledataset) |
| 3D+ cube peer | `FitsCubeDataset(paths, hdu=0, slice_index=None)` | [Data](api-data.md#fitsimagedataset-fitscubedataset) |
| 3D+ cube iterable peer | `FitsCubeIterableDataset(paths, hdu=0, slice_index=None)` | [Data](api-data.md#fitscubeiterabledataset) |
| 1D / multi-arm spectrum (map-style) | `FitsSpectrumDataset(paths, hdu=0, layout="dict")` | [Data](api-data.md#fitsspectrumdataset) |
| 1D / multi-arm spectrum (iterable) | `FitsSpectrumIterableDataset(paths, hdu=0, layout="dict")` | [Data](api-data.md#fitsspectrumiterabledataset) |
| Table map-style (fits in RAM, or `lazy=True` block cache) | `FitsTableDataset(path, hdu=1, lazy=False)` | [Data](api-data.md#fitstabledataset) |
| Table streaming (large) | `FitsTableIterableDataset(path, hdu=1, batch_size=65536)` | [Data](api-data.md#fitstableiterabledataset) |
| Multi-band samples (science, uncertainty, mask, DQ per band) | `FitsMultiBandDataset(samples, bands)` | [Data](api-data.md#fitsmultibanddataset) |
| Cutout patches | `FitsCutoutDataset(cutouts)` | [Data](api-data.md#fitscutoutdataset) |
| Survey mosaic staged cutouts | `FitsStagedCutoutIterableDataset(paths, cutouts_per_file=500)` | [Data](api-data.md#fitsstagedcutoutiterabledataset) |
| DataLoader + cache defaults | `make_loader(dataset, batch_size=32)` | [Data](api-data.md#make_loader) |
| Image stretches, normalizers, clip | `from torchfits.transforms import …` | [Transforms](api-transforms.md) |
| Shell inspect / convert | `torchfits info` / `header` / `verify` | [CLI](cli.md) |

---

## Reference Pages

| Page | What it covers |
|---|---|
| [CLI](cli.md) | `torchfits` command-line tools, exit codes, MEF defaults |
| [Core I/O](api-core-io.md) | `read`, `read_tensor`, `read_subset`, `read_hdus`, `write_tensor`, `write`, `open`, headers, HDU mutation, checksums, batch reads, cache |
| [Tables](api-tables.md) | FITS tables as dataframes: `table.read` / `read_torch` / `read_polars`, mutations, interop |
| [Data](api-data.md) | `FitsTensorDataset`, `FitsTensorIterableDataset`, `FitsCubeDataset`, `FitsSpectrumDataset`, table/cutout datasets, `make_loader`, remote prefetch |
| [Remote sources and caching](api-remote.md) | HTTP(S), VOSpace, S3/GCS/Azure and shared-filesystem sources, `stage()`, cache tiers, budget, offline mode, integrity, credentials |
| [Transforms](api-transforms.md) | Transform classes (callable protocol, not `nn.Module`) with verified math, parameters, invertibility, and when-to-use guidance |
| [Architecture](architecture.md) | C++/Python layering, I/O paths, caching, threading, CFITSIO mapping, environment variables |

---

## Package Namespaces

| Namespace | Purpose |
|---|---|
| `torchfits` (root) | I/O functions and HDU classes |
| `torchfits.hdu` | HDU/header types (`Header`, `Card`, `HDUList`, …) |
| `torchfits.table` | FITS table / dataframe I/O, mutation, interop; the `TableWriter` type `table.writer()` returns |
| `torchfits.image` | Out-of-core image writes (`writer`, `ImageWriter`) |
| `torchfits.data` | Dataset classes and loader factory |
| `torchfits.transforms` | Transform classes |
| `torchfits.cache` | Where downloaded files and sample data are stored; cache policy (`set_cache_policy`) and its errors (`OfflineError`, `CacheFullError`, `IntegrityError`) |
| `torchfits.where` | Predicate parser and evaluator |
| `torchfits.staging` | `stage()` (also at the root) and the types it hands out: `StageResult`, and `StageProgress`, the `Progress` event its `progress=` callback receives |

The compiled reader is not a public module. Use `read`, `table`, and `open`.

---

## Public API Index

The root `torchfits.__all__` (public surface; see `__all__`):

- **Image / table I/O:** `read`, `write`, `open`, `read_tensor`, `read_subset`,
  `read_hdus`, `read_batch`, `read_batch_info`, `open_subset_reader`,
  `open_table_reader`, `write_tensor`, `write_subset`
- **Skinny metadata:** `read_header`, `read_colnames`, `read_extname`,
  `read_hdu_type`, `read_keys`, `read_nrows`, `read_num_hdus`, `read_shape`,
  `read_table_info`
- **Checksums / header and HDU mutation:** `verify_checksums`,
  `write_checksums`, `update_header`, `insert_hdu`, `replace_hdu`, `delete_hdu`
- **Cache:** `get_cache_performance`, `clear_all_caches`, `clear_file_cache`
- **Remote:** `stage` (see [Remote sources and caching](api-remote.md))
- **Interop:** `to_astropy`, `to_pandas`, `to_arrow`, `to_polars`
- **HDU types:** `Header`, `Card`, `HDUList`, `TensorHDU`, `TableHDU`,
  `TableHDURef`
- **Exceptions:** `HDUNotFoundError` (unknown EXTNAME or HDU index out of
  range; see [Missing files and HDUs](api-core-io.md#missing-files-and-hdus)),
  `UnknownColumnError` (a table column name the table does not have) and
  `ColumnExistsError` (a new column name the table already has; both are
  documented in [Table Reference](api-tables.md)), `HDUTypeError` (an image
  HDU given to a table call, or the reverse), `KeywordNotFoundError` (a header
  keyword the HDU does not carry), `FITSFormatError` (not a FITS file) and its
  subclass `TruncatedFITSError` (a file shorter than its headers declare),
  `QuantizeError` (an invalid `quantize=`), the remote and cache errors
  `TransientFetchError`, `SourceAuthError`, `HttpBlockedError`,
  `OfflineError`, `CacheFullError` and `IntegrityError`, and
  `TorchFitsError`, the common base of all of them; see
  [Errors](api-core-io.md#errors)
- **Progress:** `Progress`, the event a `progress=` callback receives; see
  [Progress and cancellation](api-core-io.md#progress-and-cancellation)
- **Namespaces:** `table`, `image`, `cache`, `transforms`, `data`, `where`, `hdu`

Each entry has a reference on the pages above; common calls also have a
quick-path row.

The package is typed (`py.typed`): user code calling these functions
type-checks under `mypy --strict`. `read()` is typed `Any` because its result
depends on the HDU (a tensor, a dict of columns, a `(data, header)` pair);
`read_tensor()` returns `torch.Tensor` (a `(Tensor, Header)` pair with
`return_header=True`) and `read_header()` a `Header`, so prefer them where
the static type matters.

---

## Return types

What every public function returns. Where the annotation is `Any` (the result
depends on the HDU or on an optional package), the right-hand column says what
comes back at run time. `tests/test_docs_integrity.py` checks this table
against the live annotations, so it cannot drift.

### `torchfits`

| Function | Returns |
|---|---|
| `torchfits.read()` | `Any`: a `torch.Tensor` for an image HDU, a `dict[str, Tensor]` of columns for a table, `RandomGroups` for random groups; a `(data, Header)` pair with `return_header=True` |
| `torchfits.read_tensor()` | `Tensor`, or `tuple[Tensor, Header]` with `return_header=True` |
| `torchfits.read_subset()` | `Tensor` |
| `torchfits.read_hdus()` | `list[Any]`: one `read()` result per requested HDU |
| `torchfits.read_batch()` | `list[Tensor]` |
| `torchfits.read_batch_info()` | `Any`: a `dict` (`num_files`, `existing_files`, ...) |
| `torchfits.open_subset_reader()` | `SubsetReader` (reusable cutout reader) |
| `torchfits.open_table_reader()` | `TableReaderHandle` (reusable table reader) |
| `torchfits.open()` | `HDUList` |
| `torchfits.read_header()` | `Header` |
| `torchfits.read_keys()` | `dict[str, Any]` |
| `torchfits.read_colnames()` | `list[str]` |
| `torchfits.read_extname()` | `str \| None` |
| `torchfits.read_hdu_type()` | `str` (`"IMAGE"`, `"BINARY_TABLE"`, `"ASCII_TABLE"`, `"RANDOM_GROUPS"`) |
| `torchfits.read_nrows()` | `int` |
| `torchfits.read_num_hdus()` | `int` |
| `torchfits.read_shape()` | `tuple[int, tuple[int, ...]]`: `(bitpix, shape)` |
| `torchfits.read_table_info()` | `dict[str, Any]` (`nrows`, `colnames`, `tforms`) |
| `torchfits.write()` | `None` |
| `torchfits.write_tensor()` | `None` |
| `torchfits.write_subset()` | `None` |
| `torchfits.insert_hdu()` | `None` |
| `torchfits.replace_hdu()` | `None` |
| `torchfits.delete_hdu()` | `None` |
| `torchfits.write_checksums()` | `None` |
| `torchfits.update_header()` | `None` |
| `torchfits.verify_checksums()` | `dict[str, Any]` (`ok`, `status`, `present`, `datastatus`, `hdustatus`) |
| `torchfits.get_cache_performance()` | `dict[str, Any]` |
| `torchfits.clear_all_caches()` | `None` |
| `torchfits.clear_file_cache()` | `None` |
| `torchfits.stage()` | `StageResult` |
| `torchfits.to_arrow()` | `pa.Table` (`pyarrow.Table`) |
| `torchfits.to_pandas()` | `pd.DataFrame` (`pandas.DataFrame`) |
| `torchfits.to_polars()` | `pl.DataFrame` (`polars.DataFrame`) |
| `torchfits.to_astropy()` | `Any`: an `astropy.table.Table` (astropy is optional) |

### `torchfits.table`

| Function | Returns |
|---|---|
| `table.read()` | `Any`: a `pyarrow.Table` |
| `table.read_arrow()` | `Any`: a `pyarrow.Table` |
| `table.read_torch()` | `Any`: a `dict[str, Tensor]` (VLA columns: lists of tensors) |
| `table.read_polars()` | `FITSPolarsFrame` (a `polars.DataFrame` plus FITS metadata) |
| `table.read_astropy()` | `Any`: an `astropy.table.Table` |
| `table.scan()` | `Iterator[Any]`: `pyarrow.RecordBatch` batches |
| `table.scan_torch()` | `Iterator[dict[str, Any]]`: one `dict[str, Tensor]` per batch |
| `table.scan_polars()` | `Iterator[Any]`: `polars.DataFrame` batches |
| `table.reader()` | `Any`: a `pyarrow.RecordBatchReader` |
| `table.writer()` | `TableWriter` (context manager with `write()`, `close()`, `abort()`) |
| `table.schema()` | `Any`: a `pyarrow.Schema` |
| `table.group_members()` | `list[GroupMember]` |
| `table.dataset()` | `Any`: a `pyarrow.dataset.Dataset` |
| `table.scanner()` | `Any`: a `pyarrow.dataset.Scanner` |
| `table.to_pandas()` | `Any`: a `pandas.DataFrame` |
| `table.to_polars()` | `Any`: a `polars.DataFrame` (an iterator of them with `stream=True`) |
| `table.to_astropy()` | `Any`: an `astropy.table.Table` |
| `table.to_duckdb()` | `Any`: a `duckdb.DuckDBPyRelation` |
| `table.duckdb_query()` | `Any`: the query result as Arrow (`pyarrow.Table` or `RecordBatchReader`, by DuckDB version) |
| `table.write()` | `None` |
| `table.write_parquet()` | `None` |
| `table.write_csv()` | `None` |
| `table.write_ipc()` | `None` |
| `table.write_votable()` | `None` |
| `table.append_rows()` | `None` |
| `table.insert_rows()` | `None` |
| `table.update_rows()` | `None` |
| `table.delete_rows()` | `None` |
| `table.insert_column()` | `None` |
| `table.replace_column()` | `None` |
| `table.rename_columns()` | `None` |
| `table.drop_columns()` | `None` |
| `table.clear_cache()` | `None` |

### Other namespaces

| Function | Returns |
|---|---|
| `image.writer()` | `ImageWriter` |
| `cache.get_cache_stats()` | `Dict[str, Any]` |
| `cache.set_cache_policy()` | `None` |
| `cache.clear_cache()` | `None` |
| `cache.clear_all_caches()` | `None` |
| `data.make_loader()` | `DataLoader[Any] \| DevicePrefetcher` (a `DevicePrefetcher` when `device=` is given) |
| `data.fits_collate_fn()` | `Any`: the batch, shaped like one sample (tensors stacked, dicts and payloads collated per field) |
| `data.discover_bands()` | `list[BandInfo]` |
| `transforms.as_module()` | `AsModule` |
| `transforms.calibration_state()` | `DataState` |
| `transforms.mask_from_dq()` | `torch.Tensor` |
| `transforms.mask_from_ivar()` | `torch.Tensor` |
| `transforms.mask_from_nan()` | `torch.Tensor` |
| `transforms.combine_masks()` | `torch.Tensor \| None` |
| `transforms.apply_mask()` | `torch.Tensor` |
| `transforms.lupton_rgb()` | `torch.Tensor` |
| `transforms.rgb()` | `torch.Tensor` |
| `transforms.safe_arcsinh()` | `torch.Tensor` |
| `transforms.safe_log()` | `torch.Tensor` |
| `transforms.estimate_background()` | `Tuple[torch.Tensor, torch.Tensor]` |
| `transforms.zscale_limits()` | `Tuple[torch.Tensor, torch.Tensor]` |
| `where.parse_where_expression()` | `tuple[Any, ...]` (the parsed AST) |
| `where.parse_where_literal()` | `Any`: the Python value of the literal |
| `where.tokenize_where_expression()` | `List[Tuple[str, str]]` |
| `where.normalize_where_syntax()` | `str` |
| `where.where_columns_from_ast()` | `List[str]` |
| `where.evaluate_where()` | `np.ndarray` (a boolean row mask) |

---

## HDU Types

| Class | Description |
|---|---|
| `TensorHDU` | Image HDU with lazy `.data` (returns `DataView`) and `.header` |
| `TableHDU` | In-memory table HDU with tensor columns |
| `TableHDURef` | Lazy file-backed table handle |
| `GroupsHDU` | Random-groups primary HDU (UVFITS) in `torchfits.open()`; `.data` returns `RandomGroups` (`torchfits.hdu` only) |
| `RandomGroups` | Decoded random groups: `data`, `par_array`, `parnames`, `params`, `par()` ([Random groups](api-core-io.md#random-groups)) |
| `Header` | Dict-like FITS header preserving card order and semantics |
| `Card` | Single FITS header card: `Card(key, value, comment)` |

`TableHDU.head(n)` requires `n >= 0` and raises `ValueError` otherwise.
`TableHDURef.head(n)` treats a negative `n` as a count from the end of the
current row window.

Row windows, projections and batching share one contract:

| Call | Rule |
|---|---|
| `TableHDURef(row_slice=...)`, `read(row_slice=...)`, `head()` | The window is normalized once by the shared rule, so `num_rows` / `len(ref)` accept **exactly** the windows `read()` accepts and refuse the rest with the same message: `start >= 0`, non-negative `stop`, `step == 1`, `(start, stop)` tuple |
| `TableHDURef.select(cols)` / `TableHDURef(columns=...)` | `cols` must name at least one column. An empty list is refused with `ValueError` — the read path treats an empty projection as *unset*, so it cannot mean "no columns" |
| `TableHDU.iter_rows(batch_size)` / `TableHDURef.iter_rows(batch_size)` | `batch_size >= 1`, else `ValueError: batch_size must be > 0` (both implementations, same message) |
| `Header.update(other_header)` | Card-lossless: comments and repeated `HISTORY` / `COMMENT` lines are preserved, and a duplicated value keyword keeps its **first** occurrence. Mapping / card-sequence / keyword arguments are unchanged |
| `Header.copy()`, `h \| other`, `h \|= other`, `copy.copy` / `copy.deepcopy` / `pickle` | Return or keep a `Header` with the full card list (comments, every `HISTORY` / `COMMENT` line); `\|` and `\|=` merge like `update()`, so the merged keywords are written |
| `TableHDU.num_rows` | Derived from the column data when the table has columns, else from the header's `NAXIS2`; the header-derived form tracks `Header` edits |
| Long header string values | A value over 68 chars is stored as a `LONGSTRN` `&`+`CONTINUE` chain. `read_header(path, hdu)[key]`, `open(path)[hdu].header[key]` and the matching `Card` in `Header.cards` return the **same** characters for every content — including a chain that looks numeric (`'1234…'`) or complex (`'(1.5,2.5)…'`). A `&` with no CONTINUE after it stays literal content. `HIERARCH` keywords chain the same way. A CONTINUE card that does not directly follow a string value (after a number or a `COMMENT` card, say) is kept as its own `CONTINUE` card. A comment on a CONTINUE card is the keyword's comment. Writes add `LONGSTRN = 'OGIP 1.0'` once to a header that holds such a chain |
| `HIERARCH` keywords | A keyword longer than 8 characters or containing spaces (`"ESO DET CHIP NAME"`, or spelled `"HIERARCH ESO DET CHIP NAME"`) is written as an ESO `HIERARCH` card, upper-cased, and read back under its bare name (`header["ESO DET CHIP NAME"]`); writing a header read back reproduces the same cards |
| In-place header edits | `write_checksums()`, `update_header()` and `torchfits setkey` write cards into the header's blank padding when they fit, changing no other byte of the file. An edit that needs another 2880-byte header block is made on a copy that replaces the file atomically (the file gets a new inode; hard links keep the old content) instead of shifting the data inside the file |
| `to_arrow` / `to_polars` `vla_policy` | `"list"` or `"drop"`, checked before the data is walked (so a typo is refused even for a table with no VLA column). `to_pandas` spells its own `"object"` / `"drop"` |

---

## Limitations

- VLA columns use buffered I/O; mmap reads and in-place updates are not supported.
- Scaled table columns do not support mmap updates; use the buffered path.
- Non-CPU image tensors are copied to host before FITS writes; table-column
  handling has a separate backend path.
- Compressed writes accept tensor-convertible IMAGE-HDU payloads; table mappings
  are also supported, but dict image descriptors must contain tensor-convertible
  data.
