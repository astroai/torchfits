# Coming from astropy.io.fits

Task by task, the `astropy.io.fits` call you know and its torchfits
equivalent. Every torchfits block on this page runs, top to bottom, in the
docs test suite (`tests/test_docs_recipes.py`); the astropy blocks are
compiled there and run where astropy is installed. Paste them in order into
one session and they work as shown.

For timings of each task against astropy on the same machine, see the
[torchfits-harness scorecard](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md);
this page quotes no numbers. Coming from fitsio instead? See
[Coming from fitsio](migrate-fitsio.md). The [Cookbook](cookbook.md) runs
the same tasks as one tour.

## Sample files

The examples read three small files. Make them first:

```python
import numpy as np
import torch

import torchfits
from torchfits import HDUList, TableHDU, TensorHDU

rng = np.random.default_rng(0)
sky = torch.from_numpy(rng.normal(100.0, 5.0, (512, 512)).astype("float32"))

# A single image with a few header keywords
torchfits.write(
    "image.fits", sky, header={"OBJECT": "M31", "EXPTIME": 300.0}, overwrite=True
)

# A multi-extension file: three HDUs, two images and a table
HDUList(
    [
        TensorHDU(sky[:8, :8], header={"TELESCOP": "CFHT"}),
        TensorHDU(sky, header={"EXTNAME": "SCI"}),
        TableHDU({"ID": torch.arange(10)}, header={"EXTNAME": "CAT"}),
    ]
).write("mef.fits", overwrite=True)

# A 10,000-row catalog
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

=== "astropy"

    ```python
    from astropy.io import fits

    with fits.open("mef.fits") as hdul:
        hdul.info()
        sci_header = hdul["SCI"].header
        print(sci_header["NAXIS1"], sci_header["NAXIS2"])
    ```

=== "torchfits"

    ```python
    import torchfits

    with torchfits.open("mef.fits") as hdul:
        print(hdul)  # the hdul.info() listing
        sci_header = hdul["SCI"].header
        print(sci_header["NAXIS1"], sci_header["NAXIS2"])

    # One header, without opening the file as a whole
    header = torchfits.read_header("mef.fits", "SCI")
    assert header["EXTNAME"] == "SCI"
    ```

`torchfits.open()` reads headers lazily and never maps data until you ask
for `.data`. For one header or one value, `read_header()`, `read_keys()`,
`read_shape()` and `read_nrows()` are cheaper still: they read only what
they return.

## Read an image

=== "astropy"

    ```python
    import torch
    from astropy.io import fits

    data, header = fits.getdata("image.fits", header=True)
    # FITS is big-endian; torch.from_numpy refuses a non-native byte order
    image = torch.from_numpy(data.astype(data.dtype.newbyteorder("=")))
    ```

=== "torchfits"

    ```python
    import torchfits

    image = torchfits.read("image.fits")  # torch.Tensor, native byte order
    image, header = torchfits.read("image.fits", return_header=True)
    assert image.shape == (512, 512) and header["OBJECT"] == "M31"

    sci = torchfits.read("mef.fits", hdu="SCI")  # by EXTNAME or index
    ```

`read()` returns a `torch.Tensor` in native byte order, with the same axis
order as astropy's array (`(NAXIS2, NAXIS1)`). `device="cuda"` (or `"mps"`)
puts it on the GPU, `read_tensor()` is the typed variant that only reads
images, and `BSCALE`/`BZERO` are applied as astropy applies them
(`raw_scale=True` keeps the stored integers).

## Cut out a region

=== "astropy"

    ```python
    from astropy.io import fits

    with fits.open("image.fits") as hdul:
        stamp = hdul[0].section[100:164, 200:264]  # rows, then columns
    assert stamp.shape == (64, 64)
    ```

=== "torchfits"

    ```python
    import torchfits

    # (x1, y1, x2, y2): 0-based, half-open, x = column
    stamp = torchfits.read_subset("image.fits", 0, 200, 100, 264, 164)
    assert stamp.shape == (64, 64)
    assert torch.equal(stamp, torchfits.read("image.fits")[100:164, 200:264])
    ```

`read_subset()` reads only the rows the box covers, from a local file, a
tile-compressed image (only the tiles it touches) or an `https://` / `s3://`
URL (only those byte ranges). For many cutouts of one file,
`torchfits.open_subset_reader()` keeps the file open between them.

## Read a table subset

=== "astropy"

    ```python
    from astropy.table import Table

    cat = Table.read("catalog.fits", hdu=1)
    window = cat["RA", "DEC"][:1000]
    ```

=== "torchfits"

    ```python
    import torchfits

    window = torchfits.table.read(
        "catalog.fits", columns=["RA", "DEC"], row_slice=(0, 1000)
    )  # pyarrow.Table
    assert window.num_rows == 1000 and window.column_names == ["RA", "DEC"]

    tensors = torchfits.table.read_torch("catalog.fits", columns=["RA", "DEC"])
    ```

torchfits reads only the requested columns and rows; astropy's `Table.read`
reads the table first and slices it after. Tables come back as Arrow
(`table.read`), a dict of tensors (`table.read_torch`), Polars
(`table.read_polars`) or, when you need one, an astropy `Table`
(`table.read_astropy`, astropy installed).

## Filter rows

=== "astropy"

    ```python
    from astropy.table import Table

    cat = Table.read("catalog.fits", hdu=1)
    bright = cat[(cat["MAG"] < 18) & (cat["CLASS"] == 1)]
    ```

=== "torchfits"

    ```python
    import torchfits

    bright = torchfits.table.read("catalog.fits", where="MAG < 18 AND CLASS == 1")
    assert all(m < 18 for m in bright["MAG"].to_pylist())
    ```

`where=` is evaluated inside the reader, one row window at a time, so only
matching rows are materialised. The same expression works in
`table.scan()` (batches for tables larger than memory), the table datasets
and the CLI's `convert -w`. Nulls follow SQL rules; see
[Row filters](api-tables.md#row-filters-where).

## Write an image and a table

=== "astropy"

    ```python
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    image = np.zeros((256, 256), dtype=np.float32)
    hdu = fits.PrimaryHDU(image)
    hdu.header["OBJECT"] = "M31"
    hdu.writeto("out_astropy.fits", overwrite=True)

    Table({"RA": [10.0, 11.0], "DEC": [-5.0, -6.0]}).write(
        "cat_astropy.fits", overwrite=True
    )
    ```

=== "torchfits"

    ```python
    import numpy as np
    import torch

    import torchfits

    image = torch.zeros(256, 256)
    torchfits.write("out.fits", image, header={"OBJECT": "M31"}, overwrite=True)

    torchfits.table.write(
        "cat.fits",
        {"RA": np.array([10.0, 11.0]), "DEC": np.array([-5.0, -6.0])},
        overwrite=True,
    )
    assert torchfits.read_nrows("cat.fits", 1) == 2
    ```

Writes take tensors (on any device) or NumPy arrays, and tables as a dict of
columns, Arrow, Polars, pandas or an astropy `Table`. Every write goes to a
temp file renamed into place when complete, so a failure never leaves a
partial file, and `overwrite=False` (the default) never replaces one. For
images or tables larger than memory, `torchfits.image.writer()` and
`torchfits.table.writer()` write one section or batch at a time.

## Compress

=== "astropy"

    ```python
    from astropy.io import fits

    data = fits.getdata("image.fits")
    comp = fits.CompImageHDU(data, compression_type="RICE_1", tile_shape=(64, 64))
    fits.HDUList([fits.PrimaryHDU(), comp]).writeto("image_astropy.fits.fz", overwrite=True)
    ```

=== "torchfits"

    ```python
    import torchfits

    image = torchfits.read("image.fits")
    torchfits.write(
        "image.fits.fz", image, compress="RICE_1", tile_shape=(64, 64), overwrite=True
    )
    restored = torchfits.read("image.fits.fz", hdu=1)  # tiles decoded on all cores
    assert restored.shape == image.shape
    ```

Float images are quantized by RICE, HCOMPRESS and GZIP_2 as in astropy and
fpack (`quantize_level=`, `quantize_method=`, `dither_seed=`); `GZIP_1` is
lossless. Tables compress too (`table.write(..., compress=True)`, the FITS
4.0 tiled-table format `fpack -table` writes). From the shell,
`torchfits compress` / `decompress` replace fpack / funpack; see
[CLI recipes](cli-recipes.md#fpack-funpack-cfitsio).

## Edit a header keyword

=== "astropy"

    ```python
    from astropy.io import fits

    fits.setval("image.fits", "OBSERVER", value="Hubble")
    ```

=== "torchfits"

    ```bash
    torchfits setkey image.fits -k OBSERVER --value Hubble
    ```

    ```python
    import torchfits

    assert torchfits.read_header("image.fits")["OBSERVER"] == "Hubble"
    ```

`torchfits setkey` edits cards in place when the header's padding has room
(no data byte moves), keeps checksums valid, and refuses structural
keywords (`NAXIS`, `BITPIX`, ...). From Python, read the HDU, edit its
`Header` and write it back:

```python
import torchfits

image, header = torchfits.read("image.fits", return_header=True)
header["OBSERVER"] = "Hale"
torchfits.write("image.fits", image, header=header, overwrite=True)
assert torchfits.read_header("image.fits")["OBSERVER"] == "Hale"
```

## Checksums

=== "astropy"

    ```python
    from astropy.io import fits

    with fits.open("image.fits") as hdul:
        hdul.writeto("image_sum_astropy.fits", checksum=True, overwrite=True)
    # A mismatch is a warning when the file is opened with checksum=True
    with fits.open("image_sum_astropy.fits", checksum=True) as hdul:
        hdul[0].data
    ```

=== "torchfits"

    ```python
    import torchfits

    image = torchfits.read("image.fits")
    torchfits.write("image_sum.fits", image, checksum=True, overwrite=True)
    assert torchfits.verify_checksums("image_sum.fits")["ok"]

    torchfits.write_checksums("catalog.fits", hdu=1)  # stamp an existing file
    ```

`verify_checksums()` returns a verdict instead of warning. From the shell,
`torchfits verify` checks every HDU of many files at once and exits `4` on a
mismatch; `torchfits verify --strict` adds fitsverify's standard checks.

## Append rows to a table

=== "astropy"

    ```python
    from astropy.table import Table, vstack

    cat = Table.read("catalog.fits", hdu=1)
    new = Table({"RA": [1.0], "DEC": [2.0], "MAG": [15.0], "CLASS": [0]})
    vstack([cat, new]).write("catalog_astropy.fits", overwrite=True)  # rewrites it all
    ```

=== "torchfits"

    ```python
    import numpy as np

    import torchfits

    torchfits.table.append_rows(
        "catalog.fits",
        {
            "RA": np.array([1.0]),
            "DEC": np.array([2.0]),
            "MAG": np.array([15.0], dtype="float32"),
            "CLASS": np.array([0], dtype="int16"),
        },
    )
    assert torchfits.read_nrows("catalog.fits", 1) == 10_001
    ```

`append_rows()` extends the table in the file; `insert_rows()`,
`update_rows()`, `delete_rows()` and the column mutations (`insert_column`,
`rename_columns`, ...) work the same way. See
[Table mutation](api-tables.md#table-mutation).

## Feed a PyTorch DataLoader

=== "astropy"

    ```python
    import torch
    from astropy.io import fits
    from torch.utils.data import DataLoader, Dataset


    class FitsImages(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            data = fits.getdata(self.paths[i])
            return torch.from_numpy(data.astype(data.dtype.newbyteorder("=")))


    loader = DataLoader(FitsImages(["image.fits"] * 8), batch_size=4)
    ```

=== "torchfits"

    ```python
    from torchfits.data import FitsImageDataset, make_loader

    dataset = FitsImageDataset(["image.fits"] * 8)
    loader = make_loader(dataset, batch_size=4, num_workers=2)

    if __name__ == "__main__":  # DataLoader workers re-import this module
        for images, labels in loader:
            assert images.shape == (4, 1, 512, 512)  # (B, C, H, W)
    ```

The datasets open files per worker, read only what an item needs (cutouts,
bands, table rows), and `make_loader(..., device="cuda")` hands over
batches already on the GPU. [Data Module](api-data.md) lists them all.

## What else changes

- **Tensors, not arrays.** Images come back as `torch.Tensor` in native byte
  order; `.numpy()` gives a NumPy view on the CPU. Tables are Arrow tables
  or dicts of tensors, not `astropy.table.Table` (use `table.read_astropy`
  or `torchfits.to_astropy` when you need one).
- **Same axis order and scaling.** Shapes are `(NAXIS2, NAXIS1)` as in
  astropy; scaled integer images read as `float32` (`BITPIX` 8, 16) or
  `float64` (32, 64), and the unsigned conventions as `uint16` / `uint32` /
  `uint64`.
- **No update mode.** `torchfits.open()` is read-oriented: change a file
  with `setkey`, `write_subset()` (a box of pixels in place), the table
  mutations, `insert_hdu()` / `replace_hdu()` / `delete_hdu()`, or write a
  new file.
- **Errors are typed.** A missing extension raises
  `torchfits.HDUNotFoundError` (also a `KeyError` and `IndexError`), an
  unknown column `UnknownColumnError`, a truncated file
  `TruncatedFITSError`; see [Errors](api-core-io.md#errors).
- **Out of scope.** WCS, units and coordinate frames stay in astropy:
  read the header with torchfits and hand it to `astropy.wcs.WCS`.
