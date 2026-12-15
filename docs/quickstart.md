# Quick Start

## Install

```bash
pip install torchfits
```

The wheel bundles CFITSIO, so nothing needs compiling. For CPU-only or
specific CUDA builds of PyTorch, and the optional `cloud` extra for
`s3://`, `gs://` and `az://` URLs, see [Installation](install.md).

## Read an image

```python
import torchfits

image, header = torchfits.read("science.fits", hdu=0, return_header=True)
print(image.shape, image.dtype, header.get("OBJECT"))

# Decoded on the host, then copied to the GPU (device="mps" on Apple Silicon)
gpu_image = torchfits.read_tensor("science.fits", hdu=0, device="cuda")
```

## Read a table

```python
import torchfits

table = torchfits.table.read(
    "catalog.fits", columns=["RA", "DEC", "MAG_G"], where="MAG_G < 20.0"
)  # pyarrow.Table
df = table.to_pandas()  # needs pandas, which torchfits does not install

# Columns as a dict of torch.Tensor
tensors = torchfits.table.read_torch("catalog.fits", columns=["RA", "DEC"])
```

## From the shell

```bash
torchfits info science.fits
torchfits header science.fits -k OBJECT -k 'NAXIS*'
torchfits stats science.fits -e 0
torchfits cutout 'science.fits[100:256,100:256]' cutout.fits
torchfits convert catalog.fits bright.parquet -e 1 -w "MAG_G < 18.0"
torchfits verify science.fits
```

## Next

- [Cookbook](cookbook.md): every common task as a runnable recipe, with the
  CLI, astropy and fitsio equivalents.
- [Python Workflows](python-workflows.md): cutouts, multi-extension files,
  large tables, writing, datasets and transforms.
- [CLI Reference](cli.md) and [CLI Recipes](cli-recipes.md): every command,
  and the classic FITS tool each one replaces.
- [Machine Learning with FITS](examples-ml.md): datasets and loaders for
  training.
- [API Reference](api.md): every signature and parameter.
