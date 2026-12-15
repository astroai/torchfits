"""Vault client failures follow the fetch retry policy of every source.

The ``vos`` client reports a dropped connection or a busy data node as
cadcutils, requests or urllib3 exceptions, and once as a ``TypeError`` from
its own error path. None of them is a ``TransientFetchError`` or a type that
``is_transient`` knows, so each one ended the read at once instead of being
retried ``TORCHFITS_FETCH_RETRIES`` times; missing nodes and refused
credentials did not raise ``FileNotFoundError`` / ``PermissionError`` as the
remote-read contract says.
"""

from __future__ import annotations

import errno
import importlib.util
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

import torchfits
from torchfits._sources import base as source_base
from torchfits._sources import vos as vos_source
from torchfits._sources.base import SourceAuthError, TransientFetchError

URL = "vos:alice/data/v.fits"


def _cadcutils() -> types.ModuleType:
    """The cadcutils exception hierarchy (cadcutils/exceptions.py)."""
    mod = types.ModuleType("cadcutils.exceptions")

    class HttpException(Exception):
        def __init__(self, msg=None, orig_exception=None):
            self.orig_exception = orig_exception
            self._msg = msg
            if msg is None and orig_exception is not None:
                self._msg = str(orig_exception)

        def __str__(self):
            return "" if self._msg is None else str(self._msg)

    mod.HttpException = HttpException
    for name in (
        "UnauthorizedException",
        "ForbiddenException",
        "NotFoundException",
        "BadRequestException",
        "PreconditionFailedException",
        "AlreadyExistsException",
        "ByteLimitException",
        "InternalServerException",
        "UnexpectedException",
        "TransferException",
        "SslException",
    ):
        setattr(mod, name, type(name, (HttpException,), {}))
    return mod


class _HTTPError(Exception):
    """A requests.HTTPError-shaped error: the status is on ``.response``."""

    def __init__(self, status: int) -> None:
        super().__init__(f"{status} Server Error")
        self.response = types.SimpleNamespace(status_code=status)


@pytest.fixture
def image(tmp_path):
    data = np.arange(30 * 20, dtype=np.int32).reshape(30, 20)
    path = tmp_path / "v.fits"
    torchfits.write(str(path), data, overwrite=True)
    return data, path


@pytest.fixture
def cadc(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VOSPACE_CERTFILE", raising=False)
    monkeypatch.delenv("TORCHFITS_FETCH_RETRIES", raising=False)
    monkeypatch.setattr(source_base, "sleep", lambda s: None)
    monkeypatch.setattr(vos_source, "_idle", [])
    monkeypatch.setattr(vos_source, "_idle_key", None)
    mod = _cadcutils()
    monkeypatch.setitem(sys.modules, "cadcutils.exceptions", mod)
    return mod


def _install(monkeypatch, failures: list, src: Path) -> list[str]:
    """A vos client whose copies raise *failures* in turn, then succeed."""
    copies: list[str] = []

    class Client:
        def copy(self, uri, dest):
            copies.append(uri)
            if len(copies) <= len(failures):
                raise failures[len(copies) - 1]
            Path(dest).write_bytes(src.read_bytes())

    fake = types.ModuleType("vos")
    fake.Client = Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vos", fake)
    return copies


def test_transient_vault_failures_are_retried(cadc, image, monkeypatch):
    data, src = image
    failures = [
        cadc.TransferException("Read timeout on https://ws-uv.canfar.net/x"),
        # cadcutils' RetrySession gives up with HttpException(<last error>).
        cadc.HttpException(_HTTPError(503)),
        OSError(errno.EFAULT, "Failed copying vos:alice/data/v.fits -> /tmp/x"),
    ]
    copies = _install(monkeypatch, failures, src)
    np.testing.assert_array_equal(np.asarray(torchfits.read(URL)), data)
    assert len(copies) == 4


def test_retries_are_bounded_and_keep_the_cause(cadc, image, monkeypatch):
    _, src = image
    monkeypatch.setenv("TORCHFITS_FETCH_RETRIES", "2")
    cause = cadc.InternalServerException("boom")
    copies = _install(monkeypatch, [cause] * 5, src)
    with pytest.raises(TransientFetchError) as info:
        torchfits.read(URL)
    assert len(copies) == 3
    assert info.value.__cause__ is cause
    assert "vos:alice/data/v.fits" in str(info.value)


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (lambda c: c.NotFoundException("no such node"), FileNotFoundError),
        (
            lambda c: c.UnexpectedException(orig_exception=_HTTPError(404)),
            FileNotFoundError,
        ),
        (lambda c: c.UnauthorizedException("expired proxy"), SourceAuthError),
        (lambda c: c.ForbiddenException("not yours"), SourceAuthError),
    ],
)
def test_missing_and_refused_fail_at_once_with_typed_errors(
    cadc, image, monkeypatch, make, expected
):
    _, src = image
    copies = _install(monkeypatch, [make(cadc)] * 5, src)
    with pytest.raises(expected):
        torchfits.read(URL)
    assert len(copies) == 1


@pytest.mark.parametrize(
    "make",
    [
        lambda c: c.BadRequestException("bad view"),
        lambda c: c.SslException("certificate expired"),
        lambda c: ValueError("Bad source name"),
        lambda c: TypeError("raised outside the vos client"),
    ],
)
def test_other_failures_are_raised_unchanged(cadc, image, monkeypatch, make):
    _, src = image
    failure = make(cadc)
    copies = _install(monkeypatch, [failure] * 5, src)
    with pytest.raises(type(failure)) as info:
        torchfits.read(URL)
    assert info.value is failure
    assert len(copies) == 1


def test_type_error_inside_the_client_copy_is_retried(
    cadc, image, monkeypatch, tmp_path
):
    """vos ``Client.copy`` calls ``int(None)`` on a node without a length
    after a failed transfer; that ended a CANFAR training job."""
    data, src = image
    package = tmp_path / "site" / "vos"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        textwrap.dedent(
            f"""
            from pathlib import Path

            copies = []

            class Client:
                def copy(self, uri, dest):
                    copies.append(uri)
                    if len(copies) == 1:
                        int({{}}.get("length"))
                    Path(dest).write_bytes(Path({str(src)!r}).read_bytes())
            """
        )
    )
    spec = importlib.util.spec_from_file_location("vos", package / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "vos", module)
    np.testing.assert_array_equal(np.asarray(torchfits.read(URL)), data)
    assert len(module.copies) == 2


def test_stat_and_range_reads_map_errors_too(cadc, monkeypatch):
    class Client:
        def get_node(self, uri, force=False):
            raise cadc.NotFoundException("gone")

        def open(self, uri, view=None, byte_range=None):
            raise cadc.TransferException("Transfer error on URL")

    fake = types.ModuleType("vos")
    fake.Client = Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vos", fake)
    source = vos_source.VosSource(URL)
    with pytest.raises(FileNotFoundError):
        source.stat()
    with pytest.raises(TransientFetchError):
        source.read_range(0, 2880)


def test_requests_and_urllib3_transport_errors_are_transient():
    requests = pytest.importorskip("requests")
    urllib3 = pytest.importorskip("urllib3")
    shown = "vos:alice/x.fits"
    for exc in (
        requests.exceptions.ReadTimeout("read timed out"),
        requests.exceptions.ConnectionError("reset"),
        requests.exceptions.ChunkedEncodingError("cut"),
        urllib3.exceptions.ReadTimeoutError(None, "/x", "read timed out"),
        urllib3.exceptions.ProtocolError("Connection aborted"),
    ):
        assert isinstance(vos_source._map_error(exc, shown), TransientFetchError), exc
    ssl = requests.exceptions.SSLError("certificate verify failed")
    assert vos_source._map_error(ssl, shown) is ssl
