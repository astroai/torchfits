torchfits source distribution
=============================

This source archive includes the pinned, patched CFITSIO tree. The release
workflow builds it with a C++20 toolchain and the build dependencies listed
in pyproject.toml. Once those dependencies are installed locally, the build
can run without network access or PyTorch:

    CMAKE_ARGS=-DTORCHFITS_AUTO_VENDOR_DEPS=OFF python -m pip wheel \
      --no-index --no-deps --no-build-isolation /path/to/torchfits-VERSION.tar.gz

PyPI distributes prebuilt wheels. The GitHub Release also carries this source
archive for packagers.
