"""Portable low-level file I/O: POSIX calls, with a fallback where they are missing.

On POSIX these are the ``os`` functions themselves (no wrapper, no cost). On
Windows ``os.pread`` / ``os.pwrite`` / ``os.preadv`` do not exist and
``os.open`` defaults to text mode (CRLF translation would corrupt FITS
bytes): ``open`` adds ``O_BINARY``, and positional I/O is emulated with
``lseek`` + ``read`` / ``write`` under one lock (file descriptors are shared
by threads, and the emulation moves the file offset).

Torch-free and import-free, like :mod:`torchfits._errors`.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Sequence

O_BINARY: int = getattr(os, "O_BINARY", 0)

if hasattr(os, "pread") and hasattr(os, "pwrite") and not O_BINARY:
    open = os.open
    pread = os.pread
    pwrite = os.pwrite
else:  # pragma: no cover - exercised by tests/test_posix_fallback.py
    _lock = threading.Lock()

    def open(path: Any, flags: int, mode: int = 0o777, *, dir_fd: Any = None) -> int:  # noqa: A001
        return os.open(path, flags | O_BINARY, mode, dir_fd=dir_fd)

    def pread(fd: int, n: int, offset: int) -> bytes:
        with _lock:
            os.lseek(fd, offset, os.SEEK_SET)
            return os.read(fd, n)

    def pwrite(fd: int, data: Any, offset: int) -> int:
        with _lock:
            os.lseek(fd, offset, os.SEEK_SET)
            return os.write(fd, data)


if hasattr(os, "preadv"):
    preadv = os.preadv
else:  # pragma: no cover - exercised by tests/test_posix_fallback.py

    def preadv(fd: int, buffers: Sequence[Any], offset: int) -> int:  # type: ignore[misc]
        """Fill *buffers* from *fd* at *offset*; bytes read (like os.preadv)."""
        total = 0
        for buf in buffers:
            view = memoryview(buf).cast("B")
            data = pread(fd, len(view), offset + total)
            view[: len(data)] = data
            total += len(data)
            if len(data) < len(view):
                break
        return total


def pwrite_all(fd: int, data: Any, offset: int) -> None:
    """Write all of *data* at *offset* (``pwrite`` may write less)."""
    view = memoryview(data).cast("B")
    while len(view):
        n = pwrite(fd, view, offset)
        if n <= 0:
            raise OSError(f"pwrite wrote {n} bytes at offset {offset}")
        view = view[n:]
        offset += n


def owned_by_other_user(st: os.stat_result) -> bool:
    """*st* belongs to another user (always False where there are no uids)."""
    getuid = getattr(os, "getuid", None)
    return getuid is not None and st.st_uid != getuid()


__all__ = [
    "O_BINARY",
    "open",
    "owned_by_other_user",
    "pread",
    "preadv",
    "pwrite",
    "pwrite_all",
]
