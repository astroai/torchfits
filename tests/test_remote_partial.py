"""Partial remote reads (RC-5 / PF-3): parity with full reads, bytes fetched.

Every read of an ``http(s)://`` URL here is compared bit for bit with the
same read of the local file, against an out-of-process loopback server with
Range support, and the server log proves how much was actually fetched.
"""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import numpy as np
import pytest

import _range_http_server as range_server
import torchfits
from torchfits import http_util
from torchfits._errors import HDUNotFoundError
from torchfits._io_engine import range_fetch


def _card(key: str, value: object = None) -> str:
    if value is None:
        return key.ljust(80)
    if isinstance(value, bool):
        text = ("T" if value else "F").rjust(20)
    elif isinstance(value, str):
        text = ("'" + value.ljust(8) + "'").ljust(20)
    else:
        text = (
            repr(value).rjust(20) if isinstance(value, float) else str(value).rjust(20)
        )
    return (key.ljust(8) + "= " + text).ljust(80)


def _hdu_bytes(cards: list[str], data: bytes) -> bytes:
    header = ("".join(cards) + "END".ljust(80)).encode("ascii")
    header += b" " * (-len(header) % 2880)
    return header + data + b"\0" * (-len(data) % 2880)


_BITPIX_DTYPE = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


def image_hdu(
    array: np.ndarray, *, primary: bool, extname: str | None = None, **keys: object
) -> bytes:
    """One uncompressed image HDU; *array* is stored with its own BITPIX."""
    bitpix = {np.dtype(v).str: k for k, v in _BITPIX_DTYPE.items()}[
        array.dtype.newbyteorder(">").str
    ]
    cards = [_card("SIMPLE", True)] if primary else [_card("XTENSION", "IMAGE")]
    cards += [_card("BITPIX", bitpix), _card("NAXIS", array.ndim)]
    cards += [_card(f"NAXIS{i + 1}", n) for i, n in enumerate(reversed(array.shape))]
    cards += (
        [_card("EXTEND", True)] if primary else [_card("PCOUNT", 0), _card("GCOUNT", 1)]
    )
    if extname:
        cards.append(_card("EXTNAME", extname))
    cards += [_card(k, v) for k, v in keys.items()]
    return _hdu_bytes(cards, array.astype(array.dtype.newbyteorder(">")).tobytes())


@pytest.fixture(scope="module")
def www(tmp_path_factory):
    return tmp_path_factory.mktemp("www")


@pytest.fixture(scope="module")
def server(www, tmp_path_factory):
    proc, port, log = range_server.start(www, tmp_path_factory.mktemp("srv"))
    try:
        yield f"http://127.0.0.1:{port}", log
    finally:
        proc.kill()
        proc.wait()


@pytest.fixture(autouse=True)
def _loopback_allowed(monkeypatch, tmp_path):
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "rcache"))
    monkeypatch.delenv("TORCHFITS_HTTP_PARTIAL", raising=False)
    range_fetch.close_connection_pools()
    yield
    range_fetch.close_connection_pools()


def _hits(log: Path, name: str, since: int = 0) -> list[tuple[str, int, int, int, str]]:
    return [h for h in range_server.read_log(log)[since:] if h[0].endswith(name)]


def _mark(log: Path) -> int:
    return len(range_server.read_log(log))


@pytest.fixture(scope="module")
def mef(www) -> Path:
    """Primary int16 image, a float32 cube, a uint16 image, a 3-HDU tail."""
    rng = np.random.default_rng(7)
    blob = image_hdu(np.arange(60 * 80, dtype=np.int16).reshape(60, 80), primary=True)
    blob += image_hdu(
        rng.standard_normal((4, 300, 500)).astype(np.float32),
        primary=False,
        extname="CUBE",
    )
    blob += image_hdu(
        rng.integers(-32768, 32767, (200, 300), dtype=np.int16),
        primary=False,
        extname="U16",
        BZERO=32768,
        BSCALE=1,
    )
    for i in range(3):
        blob += image_hdu(
            np.full((10, 10), i, dtype=np.int32), primary=False, extname=f"SMALL{i}"
        )
    path = www / "mef.fits"
    path.write_bytes(blob)
    return path


def test_headers_of_every_hdu_come_from_ranged_fetches(server, mef):
    base, log = server
    url = f"{base}/mef.fits"
    since = _mark(log)
    n = torchfits.read_num_hdus(str(mef))
    assert torchfits.read_num_hdus(url) == n == 6
    for i in range(n):
        assert dict(torchfits.read_header(url, i)) == dict(
            torchfits.read_header(str(mef), i)
        )
    assert torchfits.read_shape(url, "U16") == torchfits.read_shape(str(mef), "U16")
    assert torchfits.read_extname(url, 1) == "CUBE"
    assert torchfits.read_keys(url, ["NAXIS3"], hdu="CUBE") == {"NAXIS3": 4}
    hits = _hits(log, "/mef.fits", since)
    assert all(status == 206 for _p, status, *_ in hits)
    fetched = sum(h[2] for h in hits)
    # Headers only: a few read-ahead windows, nowhere near the 2.6 MB file.
    assert fetched <= 4 * 64 * 1024 < mef.stat().st_size / 8
    assert len(hits) <= 4


def test_missing_hdu_error_names_the_url(server, mef):
    base, _log = server
    url = f"{base}/mef.fits"
    with pytest.raises(HDUNotFoundError) as info:
        torchfits.read_header(url, 9)
    assert url in str(info.value)
    with pytest.raises(HDUNotFoundError) as info:
        torchfits.read_header(url, "NOPE")
    assert url in str(info.value)


def test_gzip_remote_falls_back_to_full_download(server, mef, www):
    base, log = server
    (www / "mef.fits.gz").write_bytes(gzip.compress(mef.read_bytes()))
    since = _mark(log)
    header = torchfits.read_header(f"{base}/mef.fits.gz", 1)
    assert header["EXTNAME"] == "CUBE"
    # One validating range probe, then CFITSIO's own whole-file GET.
    assert any(h[1] == 200 for h in _hits(log, "/mef.fits.gz", since))


def test_partial_reads_can_be_turned_off(server, mef, www, monkeypatch):
    base, log = server
    shutil.copy(mef, www / "mef_off.fits")
    monkeypatch.setenv("TORCHFITS_HTTP_PARTIAL", "0")
    since = _mark(log)
    assert torchfits.read_header(f"{base}/mef_off.fits", 2)["EXTNAME"] == "U16"
    hits = _hits(log, "/mef_off.fits", since)
    assert hits and all(h[4] == "-" for h in hits)


def test_iter_fits_hdus_reports_extents():
    import io

    from torchfits._fits_structure import iter_fits_hdus

    blob = image_hdu(np.zeros((2, 3), np.int16), primary=True)
    blob += image_hdu(np.zeros((4,), np.float64), primary=False)
    extents = list(iter_fits_hdus(io.BytesIO(blob), len(blob)))
    assert [e.data_size for e in extents] == [12, 32]
    assert extents[1].header_start == 5760
    assert extents[1].data_start == 8640
    assert extents[1].end == len(blob)
