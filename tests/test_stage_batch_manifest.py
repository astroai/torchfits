"""stage() of many small filesystem files: one batch manifest per call.

The entries are promoted without a lock file or sidecar each; their metadata
lives in one ``.batch-*.json`` listed in ``.batches.json``. Everything that
reads entry metadata (hits, revalidation, pinning, ``cache ls`` / ``prune``)
must see the same entries as with per-entry sidecars.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch

import torchfits
from torchfits import _cache_store as store
from torchfits.cli.main import main


@pytest.fixture
def sources(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "shared"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    out = []
    for i in range(6):
        path = tmp_path / "src" / f"s{i}.fits"
        path.parent.mkdir(exist_ok=True)
        torchfits.write(str(path), torch.full((4, 4), float(i)), checksum=i % 2 == 0)
        out.append(str(path))
    return out


def test_batch_writes_one_manifest_and_serves_hits(tmp_path, sources):
    dest = tmp_path / "nvme"
    result = torchfits.stage(sources, to=dest)
    names = sorted(os.listdir(dest))
    assert not [n for n in names if n.endswith(".lock") and n != ".batches.json.lock"]
    assert not [n for n in names if n.startswith(".") and n.endswith(".fits.json")]
    batches = json.loads((dest / ".batches.json").read_text())
    assert len(batches) == 1 and (dest / batches[0]).is_file()
    for src in sources:
        local = Path(result.mapping[src])
        assert local.read_bytes() == Path(src).read_bytes()
        meta = store.read_sidecar(local)
        assert meta["size"] == local.stat().st_size and meta["version"]
    assert result.fetched == sources
    again = torchfits.stage(sources, to=dest)
    assert again.fetched == [] and again.paths == result.paths
    # A changed source is fetched again (its version no longer matches).
    time.sleep(0.01)
    torchfits.write(sources[0], torch.zeros(4, 4), overwrite=True)
    third = torchfits.stage(sources, to=dest)
    assert third.fetched == [sources[0]]
    local0 = Path(third.mapping[sources[0]])
    assert local0.read_bytes() == Path(sources[0]).read_bytes()


def test_pinned_batch_and_a_later_sidecar(tmp_path, sources):
    dest = tmp_path / "pinned"
    result = torchfits.stage(sources, to=dest, pin=True)
    for path in result:
        assert store.read_sidecar(Path(path))["pinned"] is True
    entry = Path(result[0])
    store.set_pinned(entry, False)  # a per-entry sidecar now wins
    assert store.read_sidecar(entry)["pinned"] is False
    assert store.read_sidecar(Path(result[1]))["pinned"] is True
    infos = {i.path.name: i for i in store.list_entries(store.Tier(dest, "dir"))}
    assert infos[entry.name].pinned is False and infos[Path(result[1]).name].pinned


def test_prune_keeps_live_manifests_and_drops_dead_ones(tmp_path, sources, capsys):
    dest = Path(os.environ["TORCHFITS_REMOTE_CACHE"])
    result = torchfits.stage(sources)
    assert Path(result[0]).parent == dest
    manifest = json.loads((dest / ".batches.json").read_text())[0]
    assert main(["cache", "prune"]) == 0
    assert (dest / manifest).is_file()
    for path in result:
        Path(path).unlink()
    # Temp files of a manifest write cut short: removed once stale.
    old = time.time() - 2 * 86400
    for name in (".batches.json.0123456789abcdef.tmp", f"{manifest}.0011.tmp"):
        (dest / name).write_text("{}")
        os.utime(dest / name, (old, old))
    assert main(["cache", "prune"]) == 0
    assert not (dest / manifest).exists()
    assert not [n for n in os.listdir(dest) if n.endswith(".tmp")]
    assert (dest / ".batches.json").exists()


def test_interrupted_batch_keeps_the_promoted_entries(tmp_path, sources, monkeypatch):
    dest = tmp_path / "cut"
    calls = {"n": 0}
    real = store._validate_payload

    def stop_third(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "_validate_payload", stop_third)
    with pytest.raises(KeyboardInterrupt):
        torchfits.stage(sources, to=dest)
    kept = [n for n in os.listdir(dest) if store.is_entry_name(n)]
    assert len(kept) == 2
    assert all(store.read_sidecar(dest / n)["size"] for n in kept)
    assert not [n for n in os.listdir(dest) if n.endswith(".partial")]


def test_a_changed_source_with_an_older_sidecar_is_fetched_once(tmp_path, sources):
    """A per-entry sidecar (a single-file stage, a pin) must not outrank the
    batch that replaces the entry: it was re-fetched on every later stage."""
    dest = tmp_path / "mixed"
    torchfits.stage([sources[0]], to=dest)  # per-entry sidecar
    time.sleep(0.01)
    torchfits.write(sources[0], torch.full((4, 4), 9.0), overwrite=True)
    first = torchfits.stage(sources, to=dest)
    assert sources[0] in first.fetched
    local = Path(first.mapping[sources[0]])
    assert not store.sidecar_path(local).exists()
    assert store.read_sidecar(local)["size"] == local.stat().st_size
    assert torchfits.stage(sources, to=dest).fetched == []


def test_batch_progress_is_live_and_a_raise_stops_it(tmp_path, sources):
    dest = tmp_path / "live"
    seen = []

    def stop(event):
        seen.append(event)
        if len(seen) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        torchfits.stage(sources, to=dest, progress=stop, workers=1)
    kept = [n for n in os.listdir(dest) if store.is_entry_name(n)]
    assert len(seen) == 2 and len(kept) == 2
    assert all(store.read_sidecar(dest / n)["size"] for n in kept)


def test_batch_keeps_the_cache_budget(tmp_path, sources, monkeypatch):
    size = Path(sources[0]).stat().st_size
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(3 * size))
    root = Path(os.environ["TORCHFITS_REMOTE_CACHE"])
    torchfits.stage(sources)
    tier = store.Tier(root, "shared", 3 * size)
    assert store.tier_usage(tier) <= 3 * size


def test_batch_disk_full_takes_the_locked_path(tmp_path, sources, monkeypatch):
    import errno

    dest = tmp_path / "full"
    real = store._validate_payload
    calls = {"n": 0}

    def full_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "_validate_payload", full_once)
    result = torchfits.stage(sources, to=dest)
    assert result.fetched == sources
    second = Path(result.mapping[sources[1]])
    assert store.sidecar_path(second).is_file()  # the per-entry protocol
    assert second.read_bytes() == Path(sources[1]).read_bytes()
