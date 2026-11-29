"""Out-of-core image writes.

:func:`writer` opens an :class:`ImageWriter` that builds one image HDU section
by section -- row bands, planes of a cube, or boxes anywhere in an
uncompressed image -- without ever holding the whole image, and publishes the
file atomically on a clean close. It is the image counterpart of
:func:`torchfits.table.writer`. In-place updates of an existing file's image
use :func:`torchfits.write_subset`.
"""

from __future__ import annotations

from ._io_engine.image_stream import ImageWriter, writer

__all__ = ["ImageWriter", "writer"]
