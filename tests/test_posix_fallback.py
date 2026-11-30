"""The Windows fallbacks of torchfits._posix, exercised on POSIX.

The module is re-imported with ``os.pread`` / ``os.pwrite`` / ``os.preadv``
removed and ``os.O_BINARY`` defined, as on Windows; the emulation must give
the same bytes as the real calls.
"""

from __future__ import annotations

import importlib
import os
import sys
import threading

import pytest

import torchfits
from torchfits import _posix


@pytest.fixture
def windows_posix(monkeypatch):
    for name in ("pread", "pwrite", "preadv"):
        monkeypatch.delattr(os, name, raising=False)
    monkeypatch.setattr(os, "O_BINARY", 0, raising=False)
    sys.modules.pop("torchfits._posix", None)
    module = importlib.import_module("torchfits._posix")
    yield module
    sys.modules["torchfits._posix"] = _posix
    torchfits._posix = _posix  # type: ignore[attr-defined]


def test_posix_uses_the_os_functions():
    if hasattr(os, "pread") and not getattr(os, "O_BINARY", 0):
        assert _posix.pread is os.pread
        assert _posix.pwrite is os.pwrite
        assert _posix.open is os.open


def test_fallback_positional_io(windows_posix, tmp_path):
    w = windows_posix
    assert w.pread is not os.__dict__.get("pread")
    path = tmp_path / "f.bin"
    path.write_bytes(bytes(range(256)) * 16)
    fd = w.open(str(path), os.O_RDWR)
    try:
        assert w.pread(fd, 4, 10) == bytes([10, 11, 12, 13])
        assert w.pread(fd, 8, 4096 - 3) == bytes([253, 254, 255])  # short at EOF
        assert w.pwrite(fd, b"\r\n\x00", 100) == 3
        assert w.pread(fd, 3, 100) == b"\r\n\x00"  # no newline translation
        a, b = bytearray(5), bytearray(7)
        assert w.preadv(fd, [a, b], 20) == 12
        assert bytes(a + b) == bytes(range(20, 32))
        tail = bytearray(10)
        assert w.preadv(fd, [tail, bytearray(4)], 4090) == 6
        assert bytes(tail[:6]) == bytes(range(250, 256))
    finally:
        os.close(fd)


def test_fallback_is_thread_safe(windows_posix, tmp_path):
    w = windows_posix
    path = tmp_path / "g.bin"
    data = os.urandom(1 << 16)
    path.write_bytes(data)
    fd = w.open(str(path), os.O_RDONLY)
    errors: list[int] = []

    def worker(seed: int) -> None:
        for i in range(200):
            off = (seed * 7919 + i * 104729) % (len(data) - 64)
            if w.pread(fd, 64, off) != data[off : off + 64]:
                errors.append(off)

    try:
        threads = [threading.Thread(target=worker, args=(s,)) for s in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        os.close(fd)
    assert errors == []


def test_fallback_open_adds_o_binary(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "O_BINARY", 0x8000, raising=False)
    seen: list[int] = []
    real_open = os.open

    def fake_open(path, flags, mode=0o777, *, dir_fd=None):
        seen.append(flags)
        return real_open(path, flags & ~0x8000, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", fake_open)
    sys.modules.pop("torchfits._posix", None)
    try:
        module = importlib.import_module("torchfits._posix")
        os.close(module.open(str(tmp_path / "h"), os.O_CREAT | os.O_WRONLY, 0o600))
    finally:
        sys.modules["torchfits._posix"] = _posix
        torchfits._posix = _posix  # type: ignore[attr-defined]
    assert seen and seen[0] & 0x8000


def test_owned_by_other_user_without_uids(monkeypatch, tmp_path):
    st = os.stat(tmp_path)
    assert _posix.owned_by_other_user(st) is False
    monkeypatch.delattr(os, "getuid", raising=False)
    assert _posix.owned_by_other_user(st) is False


def test_fallback_locks_each_descriptor_on_its_own(windows_posix, tmp_path):
    w = windows_posix
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"a" * 64)
    b.write_bytes(b"b" * 64)
    fa, fb = w.open(str(a), os.O_RDONLY), w.open(str(b), os.O_RDONLY)
    try:
        assert w._fd_lock(fa) is w._fd_lock(fa)
        assert w._fd_lock(fa) is not w._fd_lock(fb)
        with w._fd_lock(fa):  # a held lock on one file does not block another
            assert w.pread(fb, 4, 0) == b"bbbb"
    finally:
        os.close(fa)
        os.close(fb)
