"""Open failures carry CFITSIO's own reason, and TLS URLs on builds without
libcurl fail with an actionable message instead of a generic open error."""

from __future__ import annotations

import os

import pytest
import torch

import torchfits
import torchfits._C as _C
from torchfits import http_util

import _loopback_http_server as fixture_server


@pytest.fixture(autouse=True)
def _cfitsio_network_driver(monkeypatch):
    # These tests pin CFITSIO's own network driver, which http(s) reads use
    # when partial (ranged) reads are off; the partial path has its own tests
    # (tests/test_remote_partial.py).
    monkeypatch.setenv("TORCHFITS_HTTP_PARTIAL", "0")


@pytest.fixture()
def loopback(tmp_path, monkeypatch):
    proc, port, log = fixture_server.start(tmp_path)
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    try:
        yield port
    finally:
        proc.kill()
        proc.wait()


def test_has_curl_flag_is_exposed():
    assert isinstance(_C.HAS_CURL, bool)


@pytest.mark.parametrize(
    "url", ["https://archive.example.org/x.fits", "FTPS://archive.example.org/x.fits"]
)
def test_tls_url_without_libcurl_names_the_cause(monkeypatch, url):
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("8.8.8.8",))
    monkeypatch.setattr(_C, "HAS_CURL", False, raising=False)
    for fn in (torchfits.read, torchfits.read_header, torchfits.open):
        with pytest.raises(ValueError, match="without libcurl"):
            fn(url)


def test_a_local_path_with_a_tls_like_prefix_opens_without_libcurl(
    tmp_path, monkeypatch
):
    # Only a leading "scheme://" is a URL. The scheme was everything before
    # the first "://", so the local file "ftps_x/http://a.fits" (that is,
    # ftps_x/http:/a.fits) was refused as an ftps:// URL.
    monkeypatch.setattr(_C, "HAS_CURL", False, raising=False)
    monkeypatch.chdir(tmp_path)
    os.makedirs("ftps_x/http:")
    torchfits.write("ftps_x/http:/a.fits", torch.ones(2))
    assert torchfits.read("ftps_x/http://a.fits").tolist() == [1.0, 1.0]


def test_open_failure_includes_cfitsio_reason(loopback):
    url = f"http://localhost:{loopback}/missing.fits"
    with pytest.raises((OSError, RuntimeError)) as excinfo:
        torchfits.read_header(url)
    message = str(excinfo.value)
    assert f"Could not open FITS file: {url} (" in message
    assert "http_open" in message or "ffopen" in message


def test_open_does_not_repeat_its_prefix(loopback):
    url = f"http://localhost:{loopback}/missing.fits"
    with pytest.raises(RuntimeError) as excinfo:
        torchfits.open(url)
    assert str(excinfo.value).count("Failed to open FITS file") == 1


def test_cross_host_redirect_error_says_why(loopback):
    with pytest.raises((OSError, RuntimeError), match="redirect .* refused"):
        torchfits.read_header(f"http://localhost:{loopback}/redirect-other")


def test_server_closing_without_reply_raises_readable_error(loopback):
    """CFITSIO formatted an uninitialised buffer into the error stack when the
    server closed without a status line; the garbage surfaced as a
    UnicodeDecodeError instead of an I/O error."""
    url = f"http://localhost:{loopback}/no-reply.fits"
    for _ in range(3):
        with pytest.raises((OSError, RuntimeError)) as excinfo:
            torchfits.read_header(url)
        message = str(excinfo.value)
        # Nothing (stale stack bytes) after the CFITSIO reason.
        assert "http header short (http_open_network);" in message
        assert message.isascii() and message.isprintable()


@pytest.mark.parametrize("pad", [0, 2])
def test_truncated_utf8_in_error_stack_still_raises_readable_error(loopback, pad):
    """CFITSIO splits long messages at 80 bytes, which can cut a UTF-8 sequence
    in half; that used to raise UnicodeDecodeError instead of an I/O error."""
    url = f"http://localhost:{loopback}/" + "a" * pad + "é" * 60 + ".fits"
    with pytest.raises((OSError, RuntimeError)) as excinfo:
        torchfits.read_header(url)
    assert str(excinfo.value).startswith(f"Could not open FITS file: {url} (")
