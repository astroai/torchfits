# CLI Recipes

Practical, copy-pasteable shell recipes for common FITS workflows using the `torchfits` command-line interface.

!!! tip "Getting Sample Data"
    To download the sample files used in these recipes (such as `horsehead.fits` and `chandra_events.fits`), run:
    ```bash
    bash scripts/fetch_example_samples.sh
    ```
    Or use any of your own FITS files in place of the filenames below.

---

## Coming from fpack, imcopy, fitscopy, fitsverify, ftools, astropy or STILTS

Every common task of the classic FITS command-line tools, with the torchfits
command that replaces it. Paths are examples; `cat.fits` is a catalog with its
table in HDU 1, `mef.fits` a multi-extension image file.

### fpack / funpack (CFITSIO)

| Task | Classic command | torchfits |
|---|---|---|
| Rice-compress images | `fpack -r img.fits` | `torchfits compress img.fits img.fits.fz --algorithm RICE_1` |
| GZIP, shuffled GZIP, Hcompress, PLIO | `fpack -g` / `-g2` / `-h` / `-p` | `--algorithm GZIP_1` / `GZIP_2` / `HCOMPRESS_1` / `PLIO_1` |
| Tile shape; whole image as one tile | `fpack -t 100,100` / `fpack -w` | `--tile 100,100` / `--tile=-1,-1` |
| Float quantization; fixed dither seed | `fpack -q 16`; `fpack -qN 16` (seed `N`) | `-q 16`; `-q 16 --dither-seed N` |
| Keep zeros exact; no dither | `fpack -qz 4` / `fpack -q0 4` | `--quantize-method subtractive_dither_2` / `no_dither` |
| Lossless floats | `fpack -g2 -q 0` | `torchfits compress img.fits img.fits.fz --algorithm GZIP_2 -q 0` |
| Integer image as quantized floats | `fpack -i2f -q 4` | `--int-to-float -q 4` |
| Compress tables too / only tables | `fpack -table` / `fpack -tableonly` | `--table` / `--table-only` |
| Batch, writing `NAME.fz` | `fpack *.fits` | `torchfits compress *.fits --out-dir packed -J 0` |
| List the contents | `fpack -L img.fits.fz` | `torchfits info img.fits.fz` |
| Uncompress | `funpack img.fits.fz` | `torchfits decompress img.fits.fz img.fits` |
| Batch uncompress, writing `NAME` | `funpack *.fz` | `torchfits decompress *.fz --out-dir unpacked -J 0` |
| Uncompress only some HDUs | `funpack -E 2 mef.fits.fz` | `torchfits cutout 'mef.fits.fz[2]' ccd2.fits` or `torchfits decompress mef.fits.fz --split hdu -e 2 --out-dir out` |
| Compression test statistics | `fpack -T img.fits` | `torchfits compress -T img.fits` (`--json` for records) |
| Replace the input / delete it afterwards | `fpack -F img.fits` / `fpack -D img.fits` | `torchfits compress -F img.fits` / `torchfits compress -D img.fits` (writes `img.fits.fz`) (`funpack -F`/`-D`: `torchfits decompress -F`/`-D`) |

Checksums are kept as fpack keeps them (`ZHECKSUM`/`ZDATASUM`), and
`decompress` restores them as funpack does (see [`compress`](cli.md#compress)).

### imcopy and fitscopy (CFITSIO)

| Task | Classic command | torchfits |
|---|---|---|
| Copy a file | `imcopy in.fits out.fits` | `torchfits copy in.fits out.fits` |
| Image section (1-based, inclusive) | `imcopy 'in.fits[101:200,1:50]' out.fits` | `torchfits cutout 'in.fits[101:200,1:50]' out.fits` |
| Section of an extension | `imcopy 'in.fits[1][101:200,1:50]' out.fits` | `torchfits cutout 'in.fits[1][101:200,1:50]' out.fits` |
| Binned or flipped section | `imcopy 'in.fits[1:400:2,-*]' out.fits` | `torchfits cutout 'in.fits[1:400:2,-*]' out.fits` |
| Extract one extension as a file | `imcopy 'mef.fits[3]' ccd3.fits` | `torchfits copy mef.fits ccd3.fits -e 3` (bytes kept; a compressed image stays compressed) or `torchfits cutout 'mef.fits[3]' ccd3.fits` (expanded) |
| Keep some HDUs, drop others | `ftcopy` / `ftdelhdu` | `torchfits copy mef.fits subset.fits -e 0,2,5` |
| Compress or expand while copying | `imcopy in.fits 'out.fits[compress R]'` | `torchfits compress` / `torchfits decompress` |
| Row filter | `fitscopy 'cat.fits[1][MAG < 18]' out.fits` | `torchfits convert cat.fits out.fits -w "MAG < 18"` |
| Column projection | `fitscopy 'cat.fits[1][col RA;DEC]' out.fits` | `torchfits convert cat.fits out.fits -c RA,DEC` |
| Row range | `fitscopy 'cat.fits[1][#row <= 1000]' out.fits` | `torchfits convert cat.fits out.fits --row-slice :1000` |
| Filter + projection to Parquet/CSV | `fitscopy` then another tool | `torchfits convert cat.fits out.parquet -w "MAG < 18" -c RA,DEC,MAG` |

`fitscopy` keeps the other HDUs of the file around the filtered table;
`convert` writes the selected table only (with its `EXTNAME`, column cards and
other keywords). `copy` never interprets a `[...]` filter: it refuses one
instead of copying the whole file.

### fitsverify, fitscheck and fitsdiff

| Task | Classic command | torchfits |
|---|---|---|
| Check FITS standard conformance | `fitsverify in.fits` | `torchfits verify --strict in.fits` |
| One-line verdict for many files | `fitsverify -q *.fits` | `torchfits verify --strict *.fits -J 0` (exit `4` on any error) |
| Errors only | `fitsverify -e in.fits` | `torchfits verify --strict in.fits` (warnings are listed but never fail) |
| Verify checksums | `fitscheck in.fits` / `ftchecksum in.fits` | `torchfits verify in.fits` |
| Write or update checksums | `fitscheck --write in.fits` / `ftchecksum update+` | `torchfits setkey in.fits --checksum -e all` |
| Compressed or remote files | `fitsverify in.fits.gz` | `torchfits verify --strict in.fits.gz` (also `.bz2` and `https://` URLs) |
| Compare two files | `fitsdiff a.fits b.fits` | `torchfits diff a.fits b.fits` |
| Ignore keywords / comments | `fitsdiff -k DATE,ORIGIN -c '*' a.fits b.fits` | `torchfits diff a.fits b.fits --ignore-keyword DATE,ORIGIN --ignore-comment '*'` |
| Numerical tolerance | `fitsdiff -r 1e-6 -a 1e-9 a.fits b.fits` | `torchfits diff a.fits b.fits --rtol 1e-6 --atol 1e-9` |
| Ignore HDUs / table columns | `fitsdiff -u WHT -f FLUX_ERR a.fits b.fits` | `torchfits diff a.fits b.fits --ignore-hdus WHT --ignore-fields FLUX_ERR` |

`verify --strict` makes fitsverify's header and file-structure checks, not its
data-content checks; [`verify`](cli.md#verify) lists both, and the verdict
(pass/fail) matched fitsverify's on the torchfits-harness corpus and on every
deliberately broken test fixture. `fitsdiff` counts an ignored keyword in the
number of header cards; `diff` removes it before comparing.

### ftools and astropy scripts

| Task | Classic command | torchfits |
|---|---|---|
| HDU summary | `fitsinfo in.fits` / `fstruct in.fits` | `torchfits info in.fits` |
| Header listing | `ftlist in.fits H` / `fitsheader in.fits` | `torchfits header in.fits` |
| Some keywords of some HDUs | `fitsheader -e 1 -k OBJECT -k 'NAXIS*' in.fits` | `torchfits header in.fits -e 1 -k OBJECT -k 'NAXIS*'` |
| Keyword table across files | `fitsheader -t -k OBJECT *.fits` / `dfits \| fitsort` | `torchfits header *.fits --keyword-table -k OBJECT` |
| Table columns | `ftlist cat.fits C` / `fstruct` | `torchfits table cat.fits -n 0` |
| Table rows, some columns | `ftlist 'cat.fits[1]' T columns=RA,DEC rows=1-10` | `torchfits table cat.fits -c RA,DEC -n 10` |
| Table rows as CSV | `ftlist ... T > out.txt` / `stilts tcopy ofmt=csv` | `torchfits convert cat.fits out.csv -c RA,DEC --row-slice :10` |
| Add, change, rename, delete keywords | `fthedit 'in.fits[1]' OBJECT a M31` / `... OBJECT d` | `torchfits setkey in.fits -e 1 -k OBJECT --value M31` / `--delete OBJECT` / `--rename OLD=NEW` |
| Select rows | `ftselect 'cat.fits[1]' out.fits 'MAG < 18'` | `torchfits convert cat.fits out.fits -w "MAG < 18"` |
| Append the rows of several tables | `ftmerge a.fits[1],b.fits[1] out.fits` | `torchfits convert a.fits b.fits out.fits` |
| Image arithmetic | `ftimgcalc` / IRAF `imarith` | `torchfits arith a.fits b.fits --op sub -o diff.fits` |

`fthedit 'in.fits[1]' @edits.txt` applies many edits from a template file;
`torchfits setkey in.fits -e 1 --template edits.txt` reads the same syntax
(`KEY = value / comment`, `-KEY`, `-OLD NEW`, `HISTORY text`,
`COMMENT text`; see [`setkey`](cli.md#setkey)).

### STILTS (`tcopy`, `tpipe`, `tcat`)

| Task | Classic command | torchfits |
|---|---|---|
| Format conversion | `stilts tcopy in=cat.fits out=cat.csv` | `torchfits convert cat.fits cat.csv` (also `.parquet`, `.arrow`, `.tsv`, `.vot`, `.fits`) |
| VOTable output | `stilts tcopy in=cat.fits out=cat.vot ofmt=votable` | `torchfits convert cat.fits cat.vot` |
| Row selection | `stilts tpipe in=cat.fits cmd='select "MAG < 18"' out=b.fits` | `torchfits convert cat.fits b.fits -w "MAG < 18"` |
| Keep columns | `stilts tpipe in=cat.fits cmd='keepcols "RA DEC"' out=c.fits` | `torchfits convert cat.fits c.fits -c RA,DEC` |
| First N rows | `stilts tpipe in=cat.fits cmd='head 100' out=h.fits` | `torchfits convert cat.fits h.fits --row-slice :100` |
| Row range (1-based, inclusive) | `stilts tpipe in=cat.fits cmd='rowrange 101 200' out=r.fits` | `torchfits convert cat.fits r.fits --row-slice 100:200` (0-based, half-open) |
| Concatenate tables | `stilts tcat in=a.fits in=b.fits out=ab.fits` | `torchfits convert a.fits b.fits ab.fits` |
| Metadata, row count | `stilts tpipe in=cat.fits omode=meta` / `omode=count` | `torchfits table cat.fits -n 0` |

STILTS is a Java tool and not packaged on conda-forge, so the torchfits
benchmarks do not run it. Its `head` applies after a preceding `select`;
`--row-slice` applies before `--where` (as `table.read(row_slice=, where=)`
does).

### Not in the CLI: use Python

These tasks have no torchfits command on purpose: they are one or two lines of
Python on the arrays and Arrow tables torchfits returns.

- **Pixel expressions (`imexpr`, `ftimgcalc` expressions, `fitscopy` image
  calculator).** `imexpr` is not planned: an expression language in the CLI
  would duplicate PyTorch/NumPy. `torchfits.read` returns a tensor, so the
  expression is the code:

  ```bash
  python -c "import torchfits as tf; a, b = tf.read('a.fits'), tf.read('b.fits'); tf.write('ratio.fits', (a - b) / b.clamp(min=1), header=tf.read_header('a.fits'), overwrite=True)"
  ```

  ```python
  import torchfits

  a = torchfits.read("a.fits")
  torchfits.write("masked.fits", a.where(a > 100, float("nan")), overwrite=True)
  ```

- **Computed columns, sorting, column joins (`fitscopy [col X = ...]`,
  `ftsort`, `ftpaste`, STILTS `addcol` / `sort`).** Read Arrow tables, combine
  them with `pyarrow.compute`, and write the result:

  ```python
  import pyarrow.compute as pc
  import torchfits

  a = torchfits.table.read("a.fits")
  b = torchfits.table.read("b.fits", columns=["FLUX"])  # same rows as a
  t = a.append_column("FLUX", b.column("FLUX"))
  t = t.append_column("COLOR", pc.subtract(t["MAG_G"], t["MAG_R"]))
  torchfits.table.write("ab.fits", t.sort_by("RA"), overwrite=True)
  ```

- **Histograms and binned images (`fitscopy [bin X,Y]`)**: `torch.histogramdd`
  or `numpy.histogram2d` on the columns, written with `torchfits.write`.
- **Cross-matching and joins on keys (STILTS `tmatch2`, `tjoin`)**: out of
  scope for torchfits; use astropy, pandas or polars on the Arrow tables.
- **VOTable, ECSV or other input formats**: torchfits reads FITS; write FITS
  from astropy (`Table.read(...).write("x.fits")`) first.

### Timings

`min` of 3 interleaved runs on a shared 4-core machine (Linux, warm page
cache), wall clock per command including process start. Classic tools are the
conda-forge builds (CFITSIO 4.6 `fpack`/`funpack`/`imcopy`/`fitscopy`,
`fitsverify` 4.22, astropy 8.0 scripts). Every output was checked against the
classic tool's: equal pixels or rows, `torchfits diff` exit 0 where headers
match.

| Task (input) | Classic tool | Classic | torchfits | Output check |
|---|---|---|---|---|
| Rice-compress one 4096² `int16` image (32 MB) | `fpack -r` | 0.16 s | 1.33 s | equal pixels, same file size |
| Compress the tables of a 2M-row, 68 MB catalog | `fpack -tableonly` | 1.25 s | 0.61 s | equal rows, same file size |
| Expand the Rice image | `funpack` | 0.15 s | 1.42 s | equal pixels (`diff` exit 0) |
| 2000² section of a 4096² `float32` image | `imcopy` | 0.05 s | 1.27 s | `diff` exit 0 |
| Extract extension 5 of an 8-extension, 64 MB file | `imcopy 'mef.fits[5]'` | 0.01 s | 0.12 s (`copy -e 5`) | equal pixels |
| Filter + 3 columns of the catalog to FITS (333k rows) | `fitscopy` | 0.32 s | 1.63 s | equal rows |
| ... to Parquet | -- | -- | 0.60 s | -- |
| First 100k rows of the catalog to FITS | `fitscopy [#row <= 100000]` | 0.02 s | 1.21 s | equal rows |
| ... to Parquet | -- | -- | 0.40 s | -- |
| Standard checks of the catalog | `fitsverify -q` | 0.02 s | 0.16 s (`verify --strict`) | same verdict |
| Standard checks of the 8-extension file | `fitsverify -q` | 0.01 s | 0.12 s | same verdict |
| Checksums of the catalog | `fitscheck` | 0.30 s | 0.13 s (`verify`) | same verdict |
| Header listing of the 8-extension file | `fitsheader` | 0.28 s | 0.11 s | -- |
| Compare two identical 64 MB images | `fitsdiff` | 0.66 s | 1.25 s | both: identical |
| 16 × 2048² `int16` files: compress | `fpack *.fits` | 0.68 s | 1.61 s (`-J 0`) | equal pixels |
| ... expand | `funpack *.fz` | 0.66 s | 1.71 s (`-J 0`) | `diff` exit 0 per file |
| ... 1000² cutout of each | shell loop of `imcopy` | 0.19 s | 1.46 s (`--box`, `-J 0`) | `diff` exit 0 per file |
| ... standard checks | `fitsverify -q *.fits` | 0.05 s | 0.14 s (`--strict -J 0`) | same verdicts |
| ... checksums | `fitscheck *.fits` | 0.31 s | 0.14 s (`-J 0`) | same verdicts |

A torchfits command starts a Python interpreter (about 0.15 s here) and, for
commands that touch pixels (`compress`/`decompress` of images, `cutout`,
`arith`, `stats`, `transform`), PyTorch (about 1.1 s). On single files of a
few tens of MB the C tools therefore finish first for those commands; the
metadata commands (`verify`, `header`, `info`, `table`, `setkey`, `copy`),
Parquet/CSV/Arrow `convert` and `compress --table-only` do not load PyTorch
and beat `fitscheck` and `fitsheader` but not the C `fitsverify`, which starts in
milliseconds. Batches pay the start-up once (`-J` runs files in parallel inside
one process), but at these sizes the PyTorch import still dominates. Writing a
FITS table (`convert` to `.fits`) currently loads PyTorch through the table
writer, which is why the same selection to Parquet takes a third of the time.

---

## 1. Inspecting Images and Headers

```bash
# Print summary of HDUs (extensions, dimensions, data types)
torchfits info science.fits

# Compute pixel statistics (min, max, mean, standard deviation)
torchfits stats science.fits -e 0

# Print all header keywords
torchfits header science.fits

# Filter header for specific keywords (supports wildcards)
torchfits header science.fits -k OBJECT -k BITPIX -k 'NAXIS*'

# Export header cards to JSON or JSON Lines
torchfits header science.fits -k OBJECT -f json
```

---

## 2. Editing Headers

```bash
# Set or update a keyword value
torchfits setkey science.fits -k OBJECT --value "M31"

# Add a long HIERARCH keyword
torchfits setkey science.fits -k "ESO DET CHIP1 ID" --value "42"

# Rename a keyword card
torchfits setkey science.fits --rename OBJECT=TARGET

# Delete a keyword
torchfits setkey science.fits --delete TEMPKEY

# Batch edit multiple files across CPU cores (-J 0 uses all available cores)
torchfits setkey *.fits -k OBSERVER --value "astronomer" --out-dir /tmp/edited -J 0
```

---

## 3. Multi-File Header Catalog & Tables

Extract keywords across many files into a single tabular view:

```bash
# Generate a keyword summary table across all matching FITS files
torchfits header *.fits --keyword-table -k OBJECT -k FILTER -k EXPTIME

# Export the keyword catalog directly to JSON
torchfits header *.fits --keyword-table -k OBJECT -k NAXIS1 -f json
```

---

## 4. Image Arithmetic (`imarith`-style)

Perform scalar and image-to-image math directly from the shell:

```bash
# Add a scalar background offset
torchfits arith science.fits --op add --value 100 -o /tmp/science_offset.fits

# Multiply an image by a calibration factor
torchfits arith science.fits --op mul --value 1.5 -o /tmp/science_scaled.fits

# Image-to-image multiplication (science.fits × flat.fits)
torchfits arith science.fits flat.fits --op mul -o /tmp/science_calibrated.fits

# Image-to-image subtraction (science.fits - dark.fits)
torchfits arith science.fits dark.fits --op sub -o /tmp/science_sub.fits

# Batch process multiple files with parallel workers (-J 0)
torchfits arith raw_*.fits --op mul --value 2.0 --out-dir /tmp/scaled -J 0
```

---

## 5. Cutouts and Subsets

Extract specific pixel regions from 2D images or data cubes:

```bash
# Using 1-based inclusive pixel range (CFITSIO / DS9 syntax)
torchfits cutout 'science.fits[101:256,101:256]' /tmp/cutout.fits

# Using 0-based half-open bounding box (x1, y1, x2, y2)
torchfits cutout science.fits -o /tmp/cutout.fits -e 0 --box 100,100,256,256

# Make a lossless copy of an entire FITS file
torchfits copy science.fits /tmp/science_copy.fits
```

---

## 6. Astronomical Stretches & Normalizations

Apply non-linear contrast scaling and normalizations:

```bash
# Logarithmic stretch
torchfits transform science.fits --name LogStretch -o /tmp/science_log.fits

# Square-root stretch
torchfits transform science.fits --name SqrtStretch -o /tmp/science_sqrt.fits

# IRAF-style ZScale normalization
torchfits transform science.fits --name ZScaleNormalize -o /tmp/science_zscale.fits

# Percentile clipping (e.g. 1st to 99th percentile)
torchfits transform science.fits --name PercentileClipNormalize:lower_pct=1.0,upper_pct=99.0 -o /tmp/science_clipped.fits
```

---

## 7. Tile Compression & Decompression (`fpack` / `funpack`)

```bash
# Compress losslessly using the default GZIP_1 codec (creates .fits.fz)
torchfits compress science.fits /tmp/science.fits.fz

# Select Rice or Hcompress explicitly (lossy for floating-point images)
torchfits compress science.fits /tmp/science.fits.fz --algorithm RICE_1

# fpack-style controls: 100x100 tiles, finer quantization, reproducible dither
torchfits compress science.fits /tmp/science.fits.fz --algorithm RICE_1 --tile 100,100 -q 16 --dither-seed 42

# fpack -i2f: quantize an integer image as floats
torchfits compress raw.fits /tmp/raw.fits.fz --algorithm RICE_1 --int-to-float

# Decompress a tile-compressed file back to standard FITS
torchfits decompress /tmp/science.fits.fz /tmp/science_decompressed.fits

# Batch compress all FITS files in a directory using all CPU cores (NAME.fz)
torchfits compress *.fits --out-dir /tmp/compressed_dir -J 0
```

---

## 8. Table Preview, Filtering, and Conversion

Convert FITS binary/ASCII tables to modern data science formats with optional pushdown filtering:

```bash
# Preview table columns and the first 5 rows
torchfits table catalog.fits -e 1 -n 5

# Convert table HDU to Apache Parquet
torchfits convert catalog.fits /tmp/catalog.parquet -e 1

# Convert table HDU to CSV (selecting specific columns)
torchfits convert catalog.fits -o /tmp/catalog.csv -e 1 -c RA,DEC,MAG_G

# Filter and export in a single pass (STILTS-style SQL predicate)
torchfits convert catalog.fits -o /tmp/bright_stars.parquet -e 1 -w "MAG_G < 18.0 AND DEC > 0" -c RA,DEC,MAG_G

# Filter into a new FITS table, keeping TFORM/TUNIT/TNULL/EXTNAME (streamed)
torchfits convert catalog.fits -o /tmp/bright_stars.fits -e 1 -w "MAG_G < 18.0"
```

---

## 9. Color RGB Rendering

Combine 1–7 single-band FITS images into a PNG (files in blue → red order):

```bash
# Auto RGB (default)
torchfits convert g.fits r.fits i.fits -o rgb_preview.png --to png

# Astropy-parity Lupton (reddest file first)
torchfits convert r.fits g.fits b.fits -o rgb_preview.png --to png --recipe lupton --q 6 --stretch 0.4
```

---

## 10. Checksum Verification

Verify FITS `DATASUM` and `CHECKSUM` integrity:

```bash
# Verify integrity of all HDUs in a file
torchfits verify science.fits

# Batch verify all files in a folder and output status in JSON Lines format
torchfits verify *.fits -f jsonl

# fitsverify-style standard checks, also inside .gz/.bz2 files and URLs
torchfits verify --strict science.fits.gz

# Add (or refresh) CHECKSUM/DATASUM on every HDU
torchfits setkey science.fits --checksum -e all
```

---

For the classic-tool mapping and complete flag reference, see the [CLI guide](cli.md).
