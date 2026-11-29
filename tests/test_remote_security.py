"""No secrets in URLs' cache paths, sidecars, manifests, logs or errors (RC-9).

Fake credentials are planted in the environment and in signed URLs; every
surface a fetch can write to or raise through is searched for them. The SSRF
guard still blocks private hosts for every new entry point unless the
test-only opt-in is set.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import pytest

import _fault_http_server as fault
import torchfits
import torchfits.http_util as hu
from torchfits._sources import base as source_base
from torchfits.data import remote

SECRETS = (
    "SIGNATURE-0123456789abcdef",
    "AKIAFAKEACCESSKEY",
    "fake/secret+access=key",
    "session-token-zzz",
    "bearer-token-yyy",
    "hunter2pw",
)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    proc, port, log = fault.start(tmp_path_factory.mktemp("sec-server"))
    yield f"http://127.0.0.1:{port}"
    proc.kill()
    proc.wait()


@pytest.fixture
def env(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(cache))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKEACCESSKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake/secret+access=key")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "session-token-zzz")
    monkeypatch.setenv("TORCHFITS_HTTP_TOKEN", "bearer-token-yyy")
    monkeypatch.setattr(source_base, "sleep", lambda s: None)
    warnings.filterwarnings("ignore", "TORCHFITS_ALLOW_PRIVATE_HOSTS")
    return cache


def _signed(base: str, name: str, query: str = "") -> str:
    return (
        f"{base}/{name}?{query}X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Credential=AKIAFAKEACCESSKEY%2F20261129%2Fus-east-1%2Fs3"
        "&X-Amz-Security-Token=session-token-zzz"
        "&X-Amz-Signature=SIGNATURE-0123456789abcdef"
    )


def _assert_no_secret(text: str) -> None:
    for secret in SECRETS:
        assert secret not in text, f"{secret!r} leaked into: {text[:300]}"


def _scan_tree(root: Path) -> None:
    for path in root.rglob("*"):
        _assert_no_secret(str(path))
        if path.is_file() and path.suffix in (".json", ".meta"):
            _assert_no_secret(path.read_text(errors="replace"))


@pytest.mark.parametrize("status", [403, 404, 500])
def test_errors_and_logs_carry_no_secrets(server, env, caplog, status):
    url = _signed(server, f"e{status}.fits", f"k=s{status}&status={status}&times=-1&")
    caplog.set_level(logging.DEBUG)
    with pytest.raises(OSError) as info:
        remote.resolve_local_path(url)
    text = str(info.value) + repr(info.value.args)
    text += "".join(getattr(info.value, "__notes__", []))
    _assert_no_secret(text)
    assert "X-Amz-Signature=***" in str(info.value)
    _assert_no_secret(caplog.text)
    _scan_tree(env)


def test_successful_signed_fetch_leaves_no_secret_on_disk(server, env, tmp_path):
    url = _signed(server, "ok.fits", "k=sec-ok&")
    staged = torchfits.stage([url], manifest=tmp_path / "m.json", pin=True)
    assert Path(staged.mapping[url]).read_bytes() == fault.fits_bytes(20000)
    _scan_tree(env)
    _assert_no_secret((tmp_path / "m.json").read_text())


def test_retry_logs_and_prefetch_warnings_carry_no_secrets(server, env, caplog):
    caplog.set_level(logging.DEBUG)
    flaky = _signed(server, "flaky.fits", "k=sec-flaky&status=503&times=1&")
    remote.resolve_local_path(flaky)
    assert "retry 1/" in caplog.text
    broken = _signed(server, "broken.fits", "k=sec-broken&status=403&times=-1&")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        remote.prefetch_urls([broken], cache_dir=env / "prefetch")
        for t in list(remote._prefetch_threads.values()):
            t.join(timeout=30)
    with pytest.raises(OSError) as info:
        remote.resolve_local_path(broken, cache_dir=env / "prefetch")
    _assert_no_secret(str(info.value))
    _assert_no_secret(" ".join(str(w.message) for w in seen))
    _assert_no_secret(caplog.text)


def test_url_userinfo_never_reaches_messages(server, env):
    port = server.rsplit(":", 1)[1]
    url = f"http://user:hunter2pw@127.0.0.1:{port}/x.fits?k=sec-ui&status=404&times=-1"
    with pytest.raises(OSError) as info:
        remote.resolve_local_path(url)
    _assert_no_secret(str(info.value))
    _scan_tree(env)


def test_ssrf_guard_still_applies_to_staging(env, monkeypatch):
    monkeypatch.delenv("TORCHFITS_ALLOW_PRIVATE_HOSTS")
    with pytest.raises(hu.HttpBlockedError):
        torchfits.stage("http://127.0.0.1:9/x.fits")
    with pytest.raises(hu.HttpBlockedError):
        torchfits.stage("http://169.254.169.254/latest/meta-data")


def test_ssrf_block_message_redacts_the_signed_url(env, monkeypatch):
    monkeypatch.delenv("TORCHFITS_ALLOW_PRIVATE_HOSTS")
    url = _signed("http://127.0.0.1:9", "x.fits")
    with pytest.raises(hu.HttpBlockedError) as info:
        torchfits.stage(url)
    _assert_no_secret(str(info.value))
    with pytest.raises(OSError) as info:
        hu.http_read_range(url, 0, 10)
    _assert_no_secret(str(info.value))


def test_slow_dns_for_one_host_does_not_stall_pools_of_others(monkeypatch):
    """The connection-pool registry lock is not held across DNS resolution
    (review LOW)."""
    import threading

    from torchfits import http_util

    release = threading.Event()
    entered = threading.Event()

    def resolve(url):
        if "slow.example" in url:
            entered.set()
            release.wait(10)
        return ("93.184.216.34",)

    monkeypatch.setattr(http_util, "_resolve_public_addrs", resolve)
    http_util.close_connection_pools()
    slow = threading.Thread(
        target=http_util._pool_for, args=("http://slow.example/a.fits",)
    )
    slow.start()
    try:
        assert entered.wait(5)
        done = threading.Event()
        fast = threading.Thread(
            target=lambda: (http_util._pool_for("http://fast.example/b"), done.set())
        )
        fast.start()
        assert done.wait(2), "a slow resolution blocked another host's pool"
        fast.join()
    finally:
        release.set()
        slow.join()
        http_util.close_connection_pools()
