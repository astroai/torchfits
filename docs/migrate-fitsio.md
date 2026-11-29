# Coming from fitsio, CFITSIO and the FITS tools

Task by task, the [fitsio](https://github.com/esheldon/fitsio) call you know
and its torchfits equivalent, then a map for CFITSIO and CCfits code and for
the command-line tools (fpack, funpack, fitsverify, STILTS). Every
torchfits block on this page runs, top to bottom, in the docs test suite
(`tests/test_docs_recipes.py`); the fitsio blocks are compiled there and run
where fitsio is installed.

torchfits is built on CFITSIO like fitsio, so files, keywords, compression
codecs and row-filter semantics carry over; what changes is that data come
back as `torch.Tensor` and Arrow tables, and that every call opens, reads
and closes on its own (no handle to manage, safe in DataLoader workers).
Timings against fitsio for each task are in the
[torchfits-harness scorecard](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md).
Coming from astropy instead? See [Coming from astropy](migrate-astropy.md).

## Sample files

```python
import numpy as np
import torch

import torchfits
from torchfits import HDUList, TableHDU, TensorHDU

rng = np.random.default_rng(0)
sky = torch.from_numpy(rng.normal(100.0, 5.0, (512, 512)).astype("float32"))
torchfits.write(
    "image.fits", sky, header={"OBJECT": "M31", "EXPTIME": 300.0}, overwrite=True
)
HDUList(
    [
        TensorHDU(sky[:8, :8], header={"TELESCOP": "CFHT"}),
        TensorHDU(sky, header={"EXTNAME": "SCI"}),
        TableHDU({"ID": torch.arange(10)}, header={"EXTNAME": "CAT"}),
    ]
).write("mef.fits", overwrite=True)
n = 10_000
torchfits.table.write(
    "catalog.fits",
    {
        "RA": rng.uniform(0, 360, n),
        "DEC": rng.uniform(-90, 90, n),
        "MAG": rng.uniform(14, 24, n).astype("float32"),
        "CLASS": rng.integers(0, 3, n).astype("int16"),
    },
    overwrite=True,
)
```

## Open a file and inspect it

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("mef.fits") as fits:
        print(fits)
        header = fits["SCI"].read_header()
        nrows = fits["CAT"].get_nrows()
    ```

=== "torchfits"

    ```python
    import torchfits

    with torchfits.open("mef.fits") as hdul:
        print(hdul)
        header = hdul["SCI"].header
    nrows = torchfits.read_nrows("mef.fits", "CAT")
    assert nrows == 10
    ```

## Read an image

=== "fitsio"

    ```python
    import fitsio
    import torch

    data, header = fitsio.read("image.fits", header=True)
    image = torch.from_numpy(data)
    ```

=== "torchfits"

    ```python
    import torchfits

    image, header = torchfits.read("image.fits", return_header=True)
    assert image.shape == (512, 512) and header["OBJECT"] == "M31"
    sci = torchfits.read("mef.fits", hdu="SCI")
    ```

`device="cuda"` reads straight to the GPU, and `raw_scale=True` returns the
stored integers of a scaled image without applying `BSCALE`/`BZERO`.

## Cut out a region

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("image.fits") as fits:
        stamp = fits[0][100:164, 200:264]
    ```

=== "torchfits"

    ```python
    import torchfits

    # (x1, y1, x2, y2): 0-based, half-open, x = column
    stamp = torchfits.read_subset("image.fits", 0, 200, 100, 264, 164)
    assert stamp.shape == (64, 64)
    ```

For many cutouts of one file, `torchfits.open_subset_reader()` keeps it
open, the way a `fitsio.FITS` handle does. Compressed images decode only the
tiles the box touches, and `https://` / `s3://` URLs fetch only its bytes.

## Read a table subset

=== "fitsio"

    ```python
    import fitsio
    import numpy as np

    rows = fitsio.read("catalog.fits", ext=1, columns=["RA", "DEC"], rows=np.arange(1000))
    ```

=== "torchfits"

    ```python
    import torchfits

    rows = torchfits.table.read(
        "catalog.fits", columns=["RA", "DEC"], row_slice=(0, 1000)
    )  # pyarrow.Table; rows=[...] takes explicit row indices
    tensors = torchfits.table.read_torch(
        "catalog.fits", columns=["RA", "DEC"], start_row=1, num_rows=1000
    )  # dict[str, torch.Tensor]; start_row is 1-based, as in CFITSIO
    assert tensors["RA"].shape == (1000,)
    ```

## Filter rows

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("catalog.fits") as fits:
        index = fits[1].where("MAG < 18 && CLASS == 1")
        bright = fits[1].read(rows=index)
    ```

=== "torchfits"

    ```python
    import torchfits

    bright = torchfits.table.read("catalog.fits", where="MAG < 18 AND CLASS == 1")
    ```

fitsio's `where()` takes CFITSIO's row-filter syntax and returns indices;
torchfits' `where=` takes a SQL-style predicate (`AND`, `OR`, `NOT`, `IN`,
`BETWEEN`, `IS NULL`; `&&` and `||` are accepted too) and returns the
matching rows in one call. For tables larger than memory, iterate
`torchfits.table.scan(path, where=...)`.

## Write an image and a table

=== "fitsio"

    ```python
    import fitsio
    import numpy as np

    image = np.zeros((256, 256), dtype=np.float32)
    fitsio.write("out_fitsio.fits", image, header={"OBJECT": "M31"}, clobber=True)

    cat = np.zeros(2, dtype=[("RA", "f8"), ("DEC", "f8")])
    fitsio.write("cat_fitsio.fits", cat, clobber=True)
    ```

=== "torchfits"

    ```python
    import numpy as np
    import torch

    import torchfits

    torchfits.write(
        "out.fits", torch.zeros(256, 256), header={"OBJECT": "M31"}, overwrite=True
    )
    torchfits.table.write(
        "cat.fits", {"RA": np.zeros(2), "DEC": np.zeros(2)}, overwrite=True
    )
    ```

`overwrite=` is fitsio's `clobber=`. torchfits writes are atomic: a temp
file is renamed into place when complete. To add an HDU to an existing file
use `torchfits.insert_hdu()` (fitsio: `FITS(path, "rw").write(...)`); for a
table HDU, `table.writer(path, append=True)`.

## Compress

=== "fitsio"

    ```python
    import fitsio

    data = fitsio.read("image.fits")
    fitsio.write(
        "image_fitsio.fits.fz", data, compress="rice", tile_dims=[64, 64], clobber=True
    )
    ```

=== "torchfits"

    ```python
    import torchfits

    image = torchfits.read("image.fits")
    torchfits.write(
        "image.fits.fz", image, compress="RICE_1", tile_shape=(64, 64), overwrite=True
    )
    assert torchfits.read("image.fits.fz", hdu=1).shape == (512, 512)
    ```

`quantize_level=` and `dither_seed=` are fitsio's `qlevel=` and
`dither_seed=`; `quantize_method=` its `qmethod=`. torchfits encodes and
decodes tiles on all cores, with output byte-identical to a one-thread run.

## Edit a header keyword

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("image.fits", "rw") as fits:
        fits[0].write_key("OBSERVER", "Hubble", comment="who observed")
    ```

=== "torchfits"

    ```bash
    torchfits setkey image.fits -k OBSERVER --value Hubble
    ```

    ```python
    import torchfits

    assert torchfits.read_header("image.fits")["OBSERVER"] == "Hubble"
    ```

`setkey` edits in place when the header has room and keeps
`CHECKSUM`/`DATASUM` valid. From Python, write the edited `Header` back with
the data (`torchfits.write(path, data, header=header, overwrite=True)`), or
replace one HDU of a multi-extension file with `torchfits.replace_hdu()`.

## Checksums

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("image.fits", "rw") as fits:
        fits[0].write_checksum()
        fits[0].verify_checksum()  # raises on a mismatch
    ```

=== "torchfits"

    ```python
    import torchfits

    torchfits.write_checksums("image.fits", hdu=0)
    result = torchfits.verify_checksums("image.fits", hdu=0)
    assert result["ok"] and result["status"] == "ok"
    ```

`torchfits verify` checks every HDU of many files in parallel from the
shell (`-J`), and `--strict` adds fitsverify's standard checks.

## Append rows to a table

=== "fitsio"

    ```python
    import fitsio
    import numpy as np

    new = np.zeros(1, dtype=[("RA", "f8"), ("DEC", "f8"), ("MAG", "f4"), ("CLASS", "i2")])
    with fitsio.FITS("catalog.fits", "rw") as fits:
        fits[1].append(new)
    ```

=== "torchfits"

    ```python
    import numpy as np

    import torchfits

    torchfits.table.append_rows(
        "catalog.fits",
        {
            "RA": np.zeros(1),
            "DEC": np.zeros(1),
            "MAG": np.zeros(1, dtype="float32"),
            "CLASS": np.zeros(1, dtype="int16"),
        },
    )
    assert torchfits.read_nrows("catalog.fits", 1) == 10_001
    ```

Columns are matched by name; `insert_rows()`, `update_rows()` and
`delete_rows()` are fitsio's `insert_rows`, `write(..., firstrow=)` and
`delete_rows`, and `insert_column()` / `rename_columns()` /
`drop_columns()` its column calls.

## Feed a PyTorch DataLoader

=== "fitsio"

    ```python
    import fitsio
    import torch
    from torch.utils.data import DataLoader, Dataset


    class FitsImages(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            return torch.from_numpy(fitsio.read(self.paths[i]))


    loader = DataLoader(FitsImages(["image.fits"] * 8), batch_size=4)
    ```

=== "torchfits"

    ```python
    from torchfits.data import FitsImageDataset, make_loader

    loader = make_loader(FitsImageDataset(["image.fits"] * 8), batch_size=4, num_workers=2)

    if __name__ == "__main__":  # DataLoader workers re-import this module
        for images, labels in loader:
            assert images.shape == (4, 1, 512, 512)
    ```

Keeping a `fitsio.FITS` handle open across forked workers shares CFITSIO
state between processes; the torchfits datasets open per call (with a
bounded descriptor cache), so they are safe with any `num_workers` and
start method.

## CFITSIO and CCfits

The C and C++ calls and the torchfits call that does the same job:

| CFITSIO (C) | CCfits (C++) | torchfits |
|---|---|---|
| `fits_open_file` + `fits_get_num_hdus` + `fits_get_hdu_type` | `FITS f(path)`; `f.extension()` | `torchfits.open(path)`, `read_num_hdus()`, `read_hdu_type()` |
| `fits_movnam_hdu(f, ANY_HDU, "SCI", 0, ...)` | `f.extension("SCI")` | `hdu="SCI"` on every call |
| `fits_read_img` / `fits_read_pix` | `PHDU().read(array)` | `torchfits.read(path)` / `read_tensor()` |
| `fits_read_subset` | `ExtHDU::read(array, first, last, stride)` | `torchfits.read_subset(path, hdu, x1, y1, x2, y2)` |
| `fits_read_col` (per column) | `Column::read` | `torchfits.table.read_torch(path, columns=[...])` |
| `fits_select_rows` / `file.fits[1][MAG < 18]` | `Table::filter` (extended syntax) | `table.read(path, where="MAG < 18")` |
| `fits_read_key` / `fits_read_record` | `HDU::readKey` | `read_keys(path, ["EXPTIME"])`, `read_header()` |
| `fits_update_key` | `HDU::addKey` | `torchfits setkey` (CLI) |
| `fits_write_chksum` / `fits_verify_chksum` | `HDU::writeChecksum` / `verifyChecksum` | `write_checksums()` / `verify_checksums()` |
| `fits_insert_rows` / `fits_write_col` at the end | `Table::insertRows`, `Column::write` | `table.append_rows()`, `table.insert_rows()` |
| `fits_img_compress` / `fits_set_compression_type` | -- | `write(..., compress="RICE_1", tile_shape=...)` |
| `fits_read_tblbytes` loops for out-of-core tables | -- | `table.scan()` / `table.writer()` |

The vendored CFITSIO is 4.7.0 with local fixes (`extern/patches/` in the
source tree); torchfits calls it
without the global lock wherever CFITSIO is reentrant, so threads and
DataLoader workers read in parallel.

## fpack, funpack, fitsverify, ftools and STILTS

Every common command-line task has a `torchfits` subcommand: `compress` /
`decompress` for fpack / funpack (images and `-table` tables, same file
size), `copy` for imcopy, `convert --where --columns --row-slice` for
fitscopy and STILTS `tcopy` / `tpipe` / `tcat`, `verify --strict` for
fitsverify, `diff` for fitsdiff, `setkey` for fthedit and
`fitscheck --write`. [CLI recipes](cli-recipes.md#coming-from-fpack-imcopy-fitscopy-fitsverify-ftools-astropy-or-stilts)
lists them side by side with the classic command and measured timings.

```bash
torchfits compress image.fits --algorithm RICE_1 -o image_cli.fits.fz
torchfits verify --strict image_cli.fits.fz
torchfits convert catalog.fits bright.parquet --where "MAG < 18" --columns RA,DEC
```

Java users of nom.tam.fits or STILTS libraries get the same tasks from
Python with the calls above; the tables read straight into Arrow, which
Java tools read through Parquet (`torchfits convert ... out.parquet`).
