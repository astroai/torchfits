# Roadmap

torchfits reads and writes FITS as tensors and tables. 1.4 is the last
feature release of the 1.x series; the [changelog](changelog.md) lists what
each release changed.

## 1.4.x

Later 1.4 releases carry only bug fixes, each with a regression test, and
newer bundled CFITSIO. There is no 1.5.

## 2.0

2.0 is planned to read FITS data from storage straight into GPU memory,
without a host copy, and to decode compressed tiles on the GPU. The 1.x read
and write calls will stay as they are.

## Out of scope

World coordinates, units, catalog cross-matching, source finding,
spectroscopy and continuum transforms stay in other packages. Pixel
expressions are PyTorch code on the tensors torchfits returns.
