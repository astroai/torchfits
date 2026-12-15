"""VOSpace transfers are bounded, retried and typed (GitHub #290).

The ``vos`` client and cadcutils set no overall deadline, and they retry a
503 for minutes with their own sleeps: a dead vault held a job for 45
minutes. Their errors were neither retried nor typed, and one of them could
not even be printed. Now:
- a client call gives up after ``TORCHFITS_HTTP_TIMEOUT`` seconds without
  progress;
- errors a retry may cure are retried with the cache's backoff;
- what still fails raises TransientFetchError naming the URI and the host,
  as a missing node raises FileNotFoundError and a refused credential
  SourceAuthError (tests/test_vos_errors.py covers the error kinds).

The client writes through ``<name>-<md5>.part`` and resumes it: each attempt
copies into a directory of its own, so a copy that was abandoned and writes
on never shares a file with a later one, and the next attempt resumes what
an attempt that ended, or a process that exited, left.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from torchfits import _cache_store as store
from torchfits._sources import base as source_base
from torchfits._sources import vos as vos_source
from torchfits._sources.base import SourceAuthError, TransientFetchError

requests = pytest.importorskip("requests")
cadcutils_errors = pytest.importorskip("cadcutils.exceptions")

URI = "vos:alice/data/a.fits"
FITS = b"".join(
    card.encode().ljust(80)
    for card in (
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    0",
        "END",
    )
).ljust(2880)


class _Client:
    copy_impl: Callable[[str, str], None]
    node_impl: Callable[[str], Any]
    copies: list[str] = []

    def copy(self, uri: str, dest: str) -> None:
        _Client.copies.append(dest)
        type(self).copy_impl(uri, dest)

    def get_node(self, uri: str, force: bool = False) -> Any:
        return type(self).node_impl(uri)


MD5 = hashlib.md5(FITS).hexdigest()


def _write_fits(uri: str, dest: str) -> None:
    Path(dest).write_bytes(FITS)


def _like_cadcutils(
    *, step: int = len(FITS), delay: float = 0.0, fail_once_at: int | None = None
) -> tuple[Callable[[str, str], None], list[int]]:
    """A copy the way cadcutils writes one when the service sends the MD5:
    through ``<dest>-<md5>.part``, resumed when it is there, renamed at the
    end. Also returns the offsets each copy started from."""
    starts: list[int] = []
    failed: list[bool] = []

    def copy(uri: str, dest: str) -> None:
        temp = f"{dest}-{MD5}.part"
        pos = os.path.getsize(temp) if os.path.isfile(temp) else 0
        starts.append(pos)
        with open(temp, "ab") as handle:
            while pos < len(FITS):
                if fail_once_at is not None and pos >= fail_once_at and not failed:
                    failed.append(True)
                    raise requests.exceptions.ConnectionError("connection reset")
                handle.write(FITS[pos : pos + step])
                handle.flush()
                pos = min(len(FITS), pos + step)
                time.sleep(delay)
        os.rename(temp, dest)

    return copy, starts


@pytest.fixture
def fake_vos(monkeypatch, tmp_path):
    module = types.ModuleType("vos")
    module.Client = _Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vos", module)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VOSPACE_CERTFILE", raising=False)
    monkeypatch.setenv("TORCHFITS_HTTP_TIMEOUT", "0.3")
    monkeypatch.setattr(vos_source, "_idle", [])
    monkeypatch.setattr(vos_source, "_idle_key", None)
    monkeypatch.setattr(vos_source, "_POLL_S", 0.02)
    monkeypatch.setattr(source_base, "sleep", lambda s: None)
    _Client.copies = []
    monkeypatch.setattr(_Client, "copy_impl", staticmethod(_write_fits), raising=False)
    monkeypatch.setattr(
        _Client, "node_impl", staticmethod(lambda uri: None), raising=False
    )
    yield module
    _join_workers()


def _join_workers() -> None:
    for thread in threading.enumerate():
        if thread.name == "torchfits-vos":
            thread.join(timeout=10)
            assert not thread.is_alive()


def _fetch(tmp_path: Path, retries: int = 1) -> Path:
    dest = tmp_path / "cache" / ("0" * 32 + ".fits")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return store.fetch_with_retries(vos_source.VosSource(URI), dest, retries=retries)


def _leftovers(tmp_path: Path) -> list[str]:
    return sorted(
        p.name
        for p in (tmp_path / "cache").iterdir()
        if ".partial" in p.name or p.name.endswith(source_base.WORK_SUFFIX)
    )


def _work_root(tmp_path: Path) -> Path:
    dest = tmp_path / "cache" / ("0" * 32 + ".fits")
    return source_base.work_root(store.partial_path(dest))


def test_a_stalled_copy_is_abandoned_retried_and_typed(fake_vos, tmp_path):
    release = threading.Event()

    def stall(uri: str, dest: str) -> None:
        release.wait(timeout=30)
        Path(dest).write_bytes(FITS)  # far too late

    fake_vos.Client.copy_impl = staticmethod(stall)
    started = time.monotonic()
    with pytest.raises(TransientFetchError, match="no progress for 0.3s") as info:
        _fetch(tmp_path, retries=1)
    assert time.monotonic() - started < 10
    assert URI in str(info.value)
    assert len(_Client.copies) == 2  # the first attempt and one retry
    assert vos_source._idle == []  # an abandoned client is never pooled
    assert len(set(_Client.copies)) == 2  # each attempt wrote its own file
    release.set()
    _join_workers()
    assert _leftovers(tmp_path) == []  # the late copies removed their files


def test_a_slow_copy_that_keeps_writing_is_not_cut(fake_vos, tmp_path):
    def trickle(uri: str, dest: str) -> None:
        with open(dest, "wb") as handle:
            for start in range(0, len(FITS), 320):
                handle.write(FITS[start : start + 320])
                handle.flush()
                time.sleep(0.1)  # 0.9 s in all, each step within the bound

    fake_vos.Client.copy_impl = staticmethod(trickle)
    entry = _fetch(tmp_path, retries=0)
    assert entry.read_bytes() == FITS
    assert len(_Client.copies) == 1
    assert _leftovers(tmp_path) == []


def test_a_slow_copy_through_its_own_part_file_is_not_cut(fake_vos, tmp_path):
    """The client writes ``<name>-<md5>.part``, not the file it was given:
    its progress is the bytes in its attempt's directory."""
    copy, starts = _like_cadcutils(step=320, delay=0.1)  # 0.9 s in all
    fake_vos.Client.copy_impl = staticmethod(copy)
    entry = _fetch(tmp_path, retries=0)
    assert entry.read_bytes() == FITS
    assert starts == [0]
    assert _leftovers(tmp_path) == []


def test_a_copy_cut_short_is_resumed_by_the_next_attempt(fake_vos, tmp_path):
    copy, starts = _like_cadcutils(step=480, fail_once_at=1440)
    fake_vos.Client.copy_impl = staticmethod(copy)
    entry = _fetch(tmp_path, retries=1)
    assert entry.read_bytes() == FITS
    assert starts == [0, 1440]
    assert _leftovers(tmp_path) == []


def _exited_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def test_what_an_exited_process_left_is_resumed(fake_vos, tmp_path):
    root = _work_root(tmp_path)
    name = store.partial_path(tmp_path / "cache" / ("0" * 32 + ".fits")).name
    host = vos_source._HOST_ID
    left = root / f"{host}.{_exited_pid()}.0123456789ab"
    left.mkdir(parents=True)
    (left / f"{name}-{MD5}.part").write_bytes(FITS[:960])
    # Attempts another process of this host, or another host, may still be
    # writing in: never touched.
    alive = root / f"{host}.{os.getppid()}.0123456789ab"
    elsewhere = root / "otherhost.1.0123456789ab"
    for directory in (alive, elsewhere):
        directory.mkdir()
        (directory / f"{name}-{MD5}.part").write_bytes(b"x" * 100)
    copy, starts = _like_cadcutils()
    fake_vos.Client.copy_impl = staticmethod(copy)
    entry = _fetch(tmp_path, retries=0)
    assert entry.read_bytes() == FITS
    assert starts == [960]
    assert sorted(p.name for p in root.iterdir()) == sorted(
        [alive.name, elsewhere.name]
    )


def _http_error(status: int, url: str = "https://dead.example/vault/a.fits") -> Any:
    response = requests.Response()
    response.status_code = status
    response.url = url
    response._content = b"<html>Service Unavailable</html>"
    response.headers["Retry-After"] = "7"
    return requests.HTTPError(f"{status} error", response=response)


def _misbuilt_http_exception() -> Exception:
    # What cadcutils' RetrySession.send raises once its own retries run out:
    # the requests error as the *message*, so str() raises TypeError.
    return cadcutils_errors.HttpException(_http_error(503))


STATUS = {
    "cadcutils 503": 503,
    "cadcutils 500": 500,
    "cadcutils 503 as the message": 503,
}
TRANSIENT = {
    "requests ConnectionError": lambda: requests.exceptions.ConnectionError("reset"),
    "requests ReadTimeout": lambda: requests.exceptions.ReadTimeout("read timed out"),
    "requests ChunkedEncodingError": lambda: requests.exceptions.ChunkedEncodingError(
        "body cut"
    ),
    "cadcutils 503": lambda: cadcutils_errors.HttpException(
        orig_exception=_http_error(503)
    ),
    "cadcutils 500": lambda: cadcutils_errors.InternalServerException(
        orig_exception=_http_error(500)
    ),
    "cadcutils TransferException": lambda: cadcutils_errors.TransferException(
        "Read timeout on https://dead.example/vault/a.fits",
        requests.exceptions.ReadTimeout("read timed out"),
    ),
    "cadcutils 503 as the message": _misbuilt_http_exception,
}


@pytest.mark.parametrize("name", list(TRANSIENT))
def test_transient_client_errors_are_retried_and_typed(fake_vos, tmp_path, name):
    def fail(uri: str, dest: str) -> None:
        raise TRANSIENT[name]()

    fake_vos.Client.copy_impl = staticmethod(fail)
    with pytest.raises(TransientFetchError) as info:
        _fetch(tmp_path, retries=2)
    assert len(_Client.copies) == 3
    message = str(info.value)
    assert message.startswith(URI)
    if name in STATUS:
        assert "(host dead.example)" in message
        assert f"HTTP {STATUS[name]}" in message
    if name == "cadcutils 503":
        assert info.value.retry_after == 7
    assert _leftovers(tmp_path) == []


def test_the_unprintable_error_raised_inside_the_client_is_typed(
    fake_vos, tmp_path, monkeypatch
):
    """The vos client formats the misbuilt HttpException with str(), which
    raises TypeError from the client's own code."""
    package = tmp_path / "fakeclient" / "vos"
    package.mkdir(parents=True)
    (package / "client_code.py").write_text(
        "def copy(make_error):\n"
        "    try:\n"
        "        raise make_error()\n"
        "    except Exception as error:\n"
        "        raise OSError('transfer failed: ' + str(error))\n"
    )
    monkeypatch.syspath_prepend(str(package.parent))
    sys.modules.pop("vos.client_code", None)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "fake_vos_client_code", package / "client_code.py"
    )
    assert spec is not None and spec.loader is not None
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)

    def fail(uri: str, dest: str) -> None:
        code.copy(_misbuilt_http_exception)

    fake_vos.Client.copy_impl = staticmethod(fail)
    with pytest.raises(TransientFetchError, match=r"\(host dead.example\).*HTTP 503"):
        _fetch(tmp_path, retries=1)
    assert len(_Client.copies) == 2


TYPED = {
    "missing node": (
        lambda: cadcutils_errors.NotFoundException(orig_exception=_http_error(404)),
        FileNotFoundError,
        404,
    ),
    "refused credential": (
        lambda: cadcutils_errors.UnauthorizedException(orig_exception=_http_error(401)),
        SourceAuthError,
        401,
    ),
}


@pytest.mark.parametrize("name", list(TYPED))
def test_missing_and_refused_fail_at_once_typed(fake_vos, tmp_path, name):
    make, expected, status = TYPED[name]

    def fail(uri: str, dest: str) -> None:
        raise make()

    fake_vos.Client.copy_impl = staticmethod(fail)
    with pytest.raises(expected) as info:
        _fetch(tmp_path, retries=2)
    assert len(_Client.copies) == 1
    message = str(info.value)
    assert message.startswith(URI)
    assert "(host dead.example)" in message and f"HTTP {status}" in message
    assert _leftovers(tmp_path) == []


UNCHANGED = {
    "certificate": lambda: requests.exceptions.SSLError("certificate expired"),
    "expired cert (vos)": lambda: RuntimeError(
        "Expired cert. Update by running cadc-get-cert"
    ),
}


@pytest.mark.parametrize("name", list(UNCHANGED))
def test_other_client_errors_fail_at_once_as_they_are(fake_vos, tmp_path, name):
    error = UNCHANGED[name]()

    def fail(uri: str, dest: str) -> None:
        raise error

    fake_vos.Client.copy_impl = staticmethod(fail)
    with pytest.raises(type(error)) as info:
        _fetch(tmp_path, retries=2)
    assert info.value is error
    assert len(_Client.copies) == 1
    assert _leftovers(tmp_path) == []


def test_a_stalled_node_lookup_is_bounded(fake_vos):
    release = threading.Event()

    def stall(uri: str) -> Any:
        release.wait(timeout=30)
        return types.SimpleNamespace(props={"length": "2880"})

    fake_vos.Client.node_impl = staticmethod(stall)
    with pytest.raises(TransientFetchError, match="no progress"):
        vos_source.VosSource(URI).stat()
    release.set()


def test_a_cancelled_copy_stops_waiting(fake_vos, tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_HTTP_TIMEOUT", "60")
    release = threading.Event()

    def stall(uri: str, dest: str) -> None:
        Path(dest).write_bytes(FITS[:80])
        release.wait(timeout=30)

    class Cancelled(Exception):
        pass

    cancel_at = time.monotonic() + 0.2

    def check() -> None:
        if time.monotonic() > cancel_at:
            raise Cancelled

    fake_vos.Client.copy_impl = staticmethod(stall)
    part = tmp_path / "a.fits.partial"
    started = time.monotonic()
    with pytest.raises(Cancelled):
        vos_source.VosSource(URI).download(part, check=check)
    assert time.monotonic() - started < 5
    release.set()
    _join_workers()
    # Neither the partial nor its work root is left.
    assert [p.name for p in tmp_path.iterdir() if "a.fits" in p.name] == []


def test_the_cache_counts_and_removes_a_work_root(tmp_path):
    """A vos download's partial lives in its work root: the cache counts it
    with the entries and removes it with the partial and on clear."""
    from torchfits.cache import _remove_remote_downloads

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / ("1" * 32 + ".fits")).write_bytes(FITS)
    tmp = store.partial_path(cache / ("0" * 32 + ".fits"))

    def make_root() -> Path:
        attempt = source_base.work_root(tmp) / "parked.0123456789ab"
        attempt.mkdir(parents=True)
        (attempt / f"{tmp.name}-{MD5}.part").write_bytes(b"x" * 1000)
        return attempt.parent

    root = make_root()
    assert store.tier_usage(store.Tier(cache, "dir")) == len(FITS) + 1000
    store._cleanup_partial(tmp)
    assert not root.exists()
    root = make_root()
    _remove_remote_downloads(cache)
    assert not root.exists()
    assert list(cache.iterdir()) == []
