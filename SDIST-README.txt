torchfits source distribution
=============================

This source archive includes the pinned, patched CFITSIO tree. The release
workflow builds it with a C++20 toolchain and the build dependencies listed
in pyproject.toml. The build needs no PyTorch. Its runtime requirements live
in project.dependencies. With the build dependencies installed locally, run
the build offline:

    CMAKE_ARGS=-DTORCHFITS_AUTO_VENDOR_DEPS=OFF python -m pip wheel \
      --no-index --no-deps --no-build-isolation /path/to/torchfits-VERSION.tar.gz

PyPI distributes prebuilt wheels. The GitHub Release also carries this source
archive for packagers.
