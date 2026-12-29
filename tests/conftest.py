from pathlib import Path
import os
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Imported AFTER the sys.path injection so this works when torchfits is editable-installed
# (src/ on sys.path) as well as when it is also vap-installed (site-packages already has it).
from torchfits.cache import CACHE_ENV_SENTINELS  # noqa: E402


# Several CACHE_ENV_SENTINELS (KUBERNETES_SERVICE_HOST, K_SERVICE, WEBSITE_SITE_NAME, ...)
# leak into dev sandboxes and shared CI pods, where CacheConfig auto-detection would
# otherwise mis-classify the env as "cloud" / "hpc". The autouse fixture below clears the
# FULL allowlist (single source of truth: CACHE_ENV_SENTINELS imported above from
# torchfits.cache) before every test so each test starts from a clean env and can opt
# into its expected profile by setenv'ing the relevant sentinel. Tests that explicitly
# opt in (e.g. monkeypatch.setenv SLURM_JOB_ID for hpc tests, AWS_EXECUTION_ENV for cloud
# tests) still work because monkeypatch.setenv runs AFTER the fixture's delenv pass.
# Cache-tier and fetch-policy knobs: a developer shell (or a Slurm job, or a
# CANFAR session) must not change where tests' downloads land or whether they
# may fetch at all. Tests that exercise them opt in with monkeypatch.
_CACHE_POLICY_ENV = (
    "SLURM_TMPDIR",
    "TORCHFITS_LOCAL_CACHE",
    "TORCHFITS_RANGE_CACHE",
    "TORCHFITS_REMOTE_CACHE",
    "TORCHFITS_SAMPLE_CACHE",
    "TORCHFITS_OFFLINE",
    "TORCHFITS_CACHE_MAX_BYTES",
    "TORCHFITS_CACHE_VERIFY",
    "TORCHFITS_FETCH_RETRIES",
    "TORCHFITS_CACHE_KEY_IGNORE_PARAMS",
    "TORCHFITS_LOCK_TIMEOUT",
)


@pytest.fixture(autouse=True, scope="session")
def _cache_of_the_tests(tmp_path_factory):
    """The tests fill the cache and clear it with all that is in it, which must never
    be the cache of whoever runs them. For the fixtures of modules, too."""
    with pytest.MonkeyPatch.context() as patch:
        for var in _CACHE_POLICY_ENV:
            patch.delenv(var, raising=False)
        folder = tmp_path_factory.getbasetemp() / "cache-of-the-tests"
        patch.setenv("TORCHFITS_CACHE_DIR", str(folder))
        yield


@pytest.fixture(autouse=True)
def _clear_env_profile(monkeypatch, tmp_path_factory):
    for var in CACHE_ENV_SENTINELS + _CACHE_POLICY_ENV:
        monkeypatch.delenv(var, raising=False)
    from torchfits import _cache_store

    # No CANFAR /scratch auto-detection on hosts that happen to have /arc.
    monkeypatch.setattr(
        _cache_store, "_CANFAR_ARC", tmp_path_factory.getbasetemp() / "no-arc"
    )
    yield


@pytest.fixture
def next_timestamp_tick():
    """Wait until the filesystem clock has moved past ``path``'s ctime.

    Some kernels stamp file times once per clock tick (CANFAR's does), so an
    in-place rewrite in the same tick as the last write keeps the very same
    size, mtime and ctime, and no file signature can see it. A test that
    rewrites a file in place to check the change is noticed waits a tick first,
    as any real rewrite (rsync -t, cp -p, an editor) does.
    """

    def wait(path):
        target = Path(path)
        ref = os.stat(target).st_ctime_ns
        probe = target.with_name(target.name + ".tick")
        deadline = time.monotonic() + 5.0
        try:
            while time.monotonic() < deadline:
                probe.write_bytes(b"")
                if os.stat(probe).st_ctime_ns > ref:
                    return
                time.sleep(0.001)
        finally:
            probe.unlink(missing_ok=True)

    return wait


# ``performance`` tests are the large-scale probes (multi-GB sparse files,
# 10,000-HDU / 10,000-file sets): minutes of I/O and several GB of address
# space. ``pixi run test`` runs all of tests/, so they skip unless asked for
# with --run-performance (`pixi run test-scale`); CI also deselects the marker.
def pytest_addoption(parser):
    parser.addoption(
        "--run-performance",
        action="store_true",
        default=False,
        help="run tests marked performance (large-scale file probes)",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-performance"):
        return
    skip = pytest.mark.skip(reason="large-scale probe: pass --run-performance")
    for item in items:
        if "performance" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def web(tmp_path, monkeypatch):
    """A server in a thread, with an empty cache for its files."""
    from _web import serve
    from torchfits import http_util
    from torchfits._io_engine import range_fetch

    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    # Python then does not ask macOS for its proxies, which can crash a forked child.
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    for name in (
        "TORCHFITS_RANGE_CACHE",
        "TORCHFITS_REMOTE_CACHE",
        "TORCHFITS_OFFLINE",
    ):
        monkeypatch.delenv(name, raising=False)
    range_fetch.close_connection_pools()
    with serve() as server:
        yield server
    range_fetch.close_connection_pools()
