# Evaluation

Benchmarks against astropy, fitsio and the CFITSIO tools, upstream parity
runs and runs on the CANFAR science platform live in
[torchfits-harness](https://github.com/astroai/torchfits-harness); the
[scorecard](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md)
has the timings.

This repository holds the library and its tests, which run without astropy
or fitsio. To compare, install a torchfits wheel into the harness
environment and run the comparison there.

Moving code over? The [Cookbook](cookbook.md) shows each task in torchfits,
the CLI, astropy and fitsio, and [Coming from astropy](migrate-astropy.md) /
[Coming from fitsio](migrate-fitsio.md) list what else changes.
