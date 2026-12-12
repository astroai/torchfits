---
title: 'torchfits: FITS input and output for PyTorch tensors and Arrow tables'
tags:
  - Python
  - C++
  - astronomy
  - FITS
  - PyTorch
  - Apache Arrow
  - machine learning
authors:
  - name: Sébastien Fabbro
    orcid: 0000-0000-0000-0000  # TODO(author): your ORCID
    affiliation: 1
    corresponding: true
affiliations:
  - name: TODO(author) institution
    index: 1
date: 12 December 2026
bibliography: paper.bib
---

# Summary

Astronomical images and catalogues are stored and exchanged in the Flexible
Image Transport System (FITS) [@wells1981; @pence2010]. Machine-learning
work on these data mostly happens in PyTorch [@paszke2019], which knows
nothing about FITS. `torchfits` reads and writes FITS files directly as
PyTorch tensors and as Apache Arrow [@arrow] tables. It reads cutouts of
large images without loading the rest of the file, and filters table rows
with `where=` expressions evaluated in native code. It reads only the needed
byte ranges of files on HTTP servers and object stores. It also provides
datasets, data loaders, image transforms for training, and a command-line
tool for everyday FITS tasks.
The package is a C++ extension over the CFITSIO library [@pence1999], which
is bundled in prebuilt wheels for Linux and macOS, for Python 3.11 to 3.15
and PyTorch 2.12 or newer.

# Statement of need

Deep learning is now a standard tool for the analysis of imaging surveys
[@huertas2023], and training sets are built from millions of FITS image
cutouts and catalogue rows. The usual route is to read each file with
`astropy.io.fits` [@astropy2013; @astropy2018; @astropy2022] or `fitsio`
[@fitsio] into a NumPy array [@harris2020], convert it to a tensor, and
select rows and columns in Python. This route copies every pixel at least
once more than necessary. It pays Python overhead per file inside data
loaders, reads whole files when a cutout or a few rows would do, and needs
separate tools for data that live on remote servers. Each project also
re-implements the FITS conventions that turn stored integers into physical
values (`BSCALE`/`BZERO`, `BLANK`, the unsigned-integer offsets, `TNULL`),
and getting one wrong silently changes the training data.

`torchfits` is for astronomers and engineers who train models on survey
data, and for pipeline developers who want FITS I/O with the performance
and the data-type rules of CFITSIO behind a Python interface. A single call
returns a tensor with the correct dtype and scaling, on the CPU or placed on
a CUDA or Apple MPS device; a catalogue query returns an Arrow table that
Polars, pandas or DuckDB can use without a copy.

# State of the field

`astropy.io.fits` is the reference FITS implementation in Python, with
complete header and table semantics; it returns NumPy arrays, and much of its
header and table handling runs in Python. `fitsio` is a thin, fast Python
wrapper around CFITSIO that also returns NumPy arrays. CFITSIO itself and
its tools (`fpack`, `funpack`, `imcopy`, `fitsverify`) are the reference C
implementation. None of these returns tensors or Arrow tables, offers
PyTorch datasets, or reads partial byte ranges of remote files.

We built a new package rather than extend one of these because the features
above need control of the native layer: of who owns a decoded buffer and how
it crosses into PyTorch or Arrow, of the threads that decode compressed
tiles, and of which bytes are fetched from a remote file. Those choices sit
below the NumPy-centred interfaces of `astropy` and `fitsio`. `torchfits`
does not re-implement FITS: CFITSIO stays the semantic reference, and the
package interoperates with the existing tools. `torchfits` objects convert
to `astropy` ones on request, and the documentation's cookbook shows every
common task in `torchfits`, the CLI, `astropy` and `fitsio` side by side.

# Software design

The Python API calls an internal engine that dispatches each request to a
nanobind [@nanobind] extension, which drives a vendored copy of CFITSIO. The
extension targets the CPython stable ABI and links no PyTorch library:
decoded buffers reach PyTorch through DLPack [@dlpack] capsules, so one
wheel serves every PyTorch release from a floor version up. PyTorch is
imported only by calls that return tensors; header reads and the Arrow table
path never load it, because importing PyTorch costs about a second while a
header read takes microseconds.

Images are read on one of two paths. An uncompressed image whose pixels need
at most a byte swap and an integer offset is read with `pread` or a memory
map straight into the output buffer. Every other image goes through CFITSIO.
Tile-compressed images [@pence2009] are decoded in bands of whole tiles by
several threads. Each band is read through its own CFITSIO handle on the same
file, so every pixel comes from the same CFITSIO code as a serial read.
Table columns are decoded natively, and Arrow columns are zero-copy views of
the decoded buffers. `where=` predicates that are conjunctions of numeric
comparisons are evaluated in a native scan, so rows that fail are never
decoded.

Remote reads fetch only the byte ranges a call needs over HTTPS or from S3,
Google Cloud Storage and Azure object stores. They keep those ranges in a
cache pinned to the object's version, so a file rewritten on the server is
never mixed with stale bytes. On batch systems the cache uses node-local
storage when it detects some (`SLURM_TMPDIR`, a job's `TMPDIR`, or the
`/scratch` volume of a CANFAR [@gaudet2010] session) ahead of shared
storage. For training, `FitsImageDataset` and `make_loader` feed PyTorch data
loaders and can stage remote files to local disk once per node. Transforms
include display stretches such as the arcsinh stretch [@lupton2004]. They also
include storage transforms that apply or invert the FITS scaling cards.

The main trade-off is that every fast path must give the same answer as
CFITSIO, or the read falls back to CFITSIO. About 6,500 tests and a
fixed-seed fuzz lane pin these rules: the integer conventions, null values,
truncated and malformed files, and the security checks on file names, which
CFITSIO would otherwise interpret as commands, URLs or filters. A separate
repository, `torchfits-harness` [@harness], holds about 3,000 more tests:
benchmarks, upstream parity tests against `astropy`, `fitsio` and CFITSIO,
and release scorecards. It runs on GitHub-hosted runners, on macOS, and in
CANFAR sessions, where a job sees all CPUs of a shared node but may use only
a few.

# Research impact statement

The 1.4.0 release was scored against the other libraries on five hosts:
GitHub Linux x86_64 and aarch64 runners, an Apple M2 laptop, and two CANFAR
sessions. On the 25 image and table cases compared with `fitsio`, `torchfits`
is faster in 23 to 25, with the rest ties, and its geometric-mean time ratio
is 0.25 to 0.29. Against `astropy` it is faster in 25 or 26 of 26 cases, with
a ratio of 0.11 to 0.13. Against CFITSIO called directly from C it is faster
in 21 to 24 of 25 cases and slower in none [@harness]. Its only losses are
single command-line invocations against the C tools, where the Python start-up
time dominates.

TODO(author): name the projects, surveys or publications that use
`torchfits`, for example training sets built from CANFAR-hosted survey
data. JOSS asks for realized impact or credible near-term significance,
stated specifically.

# AI usage disclosure

Generative AI coding assistants were used throughout the development of
`torchfits`. These were Anthropic's Claude models through Claude Code,
Cursor, Google Jules and Codebuff. Of the 2,424 commits in the repository
at the time of writing, 1,461 (60%) either were made by an AI agent or
carry an AI co-author trailer.
TODO(author): add the model versions if you want them named.
The assistants wrote code, tests and documentation and carried out code
audits. Claude Code also produced the first draft of this paper from
the repository's code, documentation and benchmark records.
TODO(author): confirm or edit this sentence: "The author reviewed, edited
and validated all AI-assisted contributions and made the design decisions
described in this paper."

# Acknowledgements

Testing and benchmarking used the Canadian Advanced Network for Astronomical
Research (CANFAR) [@gaudet2010]. TODO(author): funding sources.

# References
