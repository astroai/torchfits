# Cookbook

The common FITS tasks, each as the shortest torchfits recipe in Python and,
where there is one, on the command line. The page is a tour: run the blocks
top to bottom in one directory and each one works on the files the earlier
ones made. The docs test suite does exactly that (`tests/test_docs_recipes.py`),
so every recipe here runs as printed.

The task list is the one
[torchfits-harness](https://github.com/astroai/torchfits-harness) implements
with astropy, fitsio and the CFITSIO tools (`pixi run cookbook` there),
recording lines of code and wall time for each library side by side. Moving
from one of them? The [astropy](migrate-astropy.md) and
[fitsio](migrate-fitsio.md) guides put the two calls next to each other.

## Sample files

A 2048 × 2048 image, a 9-HDU multi-extension file, a 200,000-row catalog
with 8 columns and 64 small stamps:

```python
from pathlib import Path

import numpy as np
import torch

import torchfits
from torchfits import HDUList, TableHDU, TensorHDU

rng = np.random.default_rng(0)
image = torch.from_numpy(rng.normal(100.0, 5.0, (2048, 2048)).astype("float32"))
torchfits.write("image.fits", image, header={"OBJECT": "M31"}, overwrite=True)

HDUList(
    [TensorHDU(image[:16, :16], header={"TELESCOP": "CFHT"})]
    + [TensorHDU(image[:256, :256], header={"EXTNAME": f"CCD{i}"}) for i in range(8)]
).write("mef.fits", overwrite=True)

n = 200_000
torchfits.table.write(
    "catalog.fits",
    {
        "ID": np.arange(n),
        "RA": rng.uniform(0, 360, n),
        "DEC": rng.uniform(-90, 90, n),
        "MAG": rng.uniform(14, 26, n).astype("float32"),
        "MAGERR": rng.uniform(0, 0.2, n).astype("float32"),
        "FLUX": rng.lognormal(0, 1, n).astype("float32"),
        "CLASS": rng.integers(0, 3, n).astype("int16"),
        "FLAGS": rng.integers(0, 256, n).astype("int32"),
    },
    overwrite=True,
)

Path("stamps").mkdir(exist_ok=True)
for i in range(64):
    torchfits.write(f"stamps/{i:02d}.fits", image[:64, i : i + 64], overwrite=True)
```

## Open / inspect

List the HDUs of a multi-extension file.

```python
import torchfits

with torchfits.open("mef.fits") as hdul:
    print(hdul)
```

```bash
torchfits info mef.fits
torchfits header mef.fits -e 1 -k 'NAXIS*'
```

One header or a few values without opening the whole file:
`torchfits.read_header(path, hdu)`, `read_keys(path, ["EXPTIME"])`,
`read_shape(path, hdu)`, `read_nrows(path, hdu)`.

## Read image

A whole image as a `torch.Tensor` (add `device="cuda"` for the GPU).

```python
import torchfits

image = torchfits.read("image.fits")
assert image.shape == (2048, 2048)
```

## Cutout

64 × 64 pixels at (1000, 1000); the box is `x1, y1, x2, y2`, 0-based and
half-open.

```python
import torchfits

stamp = torchfits.read_subset("image.fits", 0, 1000, 1000, 1064, 1064)
assert stamp.shape == (64, 64)
```

```bash
torchfits cutout image.fits stamp.fits --box 1000,1000,1064,1064
```

The same call reads only the touched tiles of a compressed image and only
the touched byte ranges of an `https://` or `s3://` URL.

## Read table subset

Two of eight columns, rows 100,000 to 101,000.

```python
import torchfits

subset = torchfits.table.read(
    "catalog.fits", columns=["RA", "MAG"], row_slice=(100_000, 101_000)
)
assert subset.num_rows == 1000
```

```bash
torchfits convert catalog.fits subset.parquet -c RA,MAG --row-slice 100000:101000
```

`table.read` returns a `pyarrow.Table`; `table.read_torch` a dict of
tensors, `table.read_polars` a Polars frame.

## Filter

Rows with `MAG > 25`, evaluated inside the reader.

```python
import torchfits

faint = torchfits.table.read("catalog.fits", where="MAG > 25")
```

```bash
torchfits convert catalog.fits faint.fits --where "MAG > 25"
```

For tables larger than memory, iterate
`torchfits.table.scan(path, where=...)` instead: one batch at a time.

## Convert

The whole catalog to Parquet, and a Parquet file back to FITS (streamed,
one row group at a time).

```python
import pyarrow.parquet as pq

import torchfits

torchfits.table.write_parquet("catalog.parquet", "catalog.fits")
torchfits.table.write(
    "roundtrip.fits", pq.ParquetFile("catalog.parquet").iter_batches()
)
```

```bash
torchfits convert catalog.fits catalog_cli.parquet
torchfits convert catalog.fits catalog.csv -c ID,RA,DEC
```

`convert` reads FITS and writes Parquet, CSV, TSV, Arrow IPC or FITS
(the format follows the output's extension, or `--to`).

## Write

A 1024 × 1024 `float32` image, with a header keyword.

```python
import torch

import torchfits

torchfits.write(
    "out.fits", torch.zeros(1024, 1024), header={"OBJECT": "M31"}, overwrite=True
)
```

Tables: `torchfits.table.write(path, columns)` takes a dict of arrays or
tensors, Arrow, Polars, pandas or an astropy `Table`. For outputs larger
than memory, `torchfits.image.writer()` and `torchfits.table.writer()`.

## Compress

A 1024 × 1024 `int16` image with RICE_1 (lossless for integers).

```python
import torch

import torchfits

counts = torch.randint(0, 4000, (1024, 1024), dtype=torch.int16)
torchfits.write("counts.fits.fz", counts, compress="RICE_1", overwrite=True)
assert torch.equal(torchfits.read("counts.fits.fz", hdu=1), counts)
```

```bash
torchfits compress image.fits -o image.fits.fz --algorithm RICE_1
torchfits decompress image.fits.fz -o image_back.fits
```

## Edit header

Set `OBJECT` in the primary header, in place.

```bash
torchfits setkey image.fits -k OBJECT --value "NGC 224"
```

```python
import torchfits

assert torchfits.read_header("image.fits")["OBJECT"] == "NGC 224"
```

`setkey` writes into the header's spare space when there is room (no data
byte moves) and keeps checksums valid. Python has no in-place header call:
read the HDU, edit its `Header`, and write it back.

## Verify

Stamp, then check the checksums of every HDU of a file; `--strict` adds
fitsverify's standard checks.

```python
import torchfits

torchfits.write(
    "checked.fits", torchfits.read("image.fits"), checksum=True, overwrite=True
)
assert torchfits.verify_checksums("checked.fits")["ok"]
```

```bash
torchfits setkey mef.fits --checksum -e all
torchfits verify mef.fits
torchfits verify --strict mef.fits catalog.fits
```

`torchfits verify` exits `4` on a checksum mismatch or (with `--strict`) a
standard error, so it works as a gate in scripts.

## Append rows

1000 rows to the 200,000-row catalog, in place.

```python
import numpy as np

import torchfits

new = {
    "ID": np.arange(200_000, 201_000),
    "RA": np.zeros(1000),
    "DEC": np.zeros(1000),
    "MAG": np.full(1000, 20.0, dtype="float32"),
    "MAGERR": np.zeros(1000, dtype="float32"),
    "FLUX": np.ones(1000, dtype="float32"),
    "CLASS": np.zeros(1000, dtype="int16"),
    "FLAGS": np.zeros(1000, dtype="int32"),
}
torchfits.table.append_rows("catalog.fits", new)
assert torchfits.read_nrows("catalog.fits", 1) == 201_000
```

`insert_rows`, `update_rows`, `delete_rows` and the column calls
(`insert_column`, `rename_columns`, `drop_columns`, ...) edit tables the
same way.

## Build a DataLoader

One epoch over the 64 stamp files, batch 16.

```python
from torchfits.data import FitsImageDataset, make_loader

loader = make_loader(
    FitsImageDataset("stamps/*.fits", return_label=False), batch_size=16
)

if __name__ == "__main__":  # DataLoader workers re-import this module
    for batch in loader:
        assert batch.shape == (16, 1, 64, 64)
```

`num_workers=`, `device="cuda"` (batches copied to the GPU one step ahead),
`pad=` / `bucket_by=` for ragged samples and `stage=True` for remote files
are arguments of the same call; see [Data Module](api-data.md).
