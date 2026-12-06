"""Per-item overhead cuts in the image datasets return the same items.

``FitsTensorDataset.__getitems__`` (DataLoader's batched fetch) reads
single-HDU items (a remote one once its cached copy is resolved) without
``__getitem__``'s dispatch, the single-HDU
payload skips the general assembly, and integer labels use
``torch.scalar_tensor``. Each must be indistinguishable from the general path.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

import torchfits
from torchfits.data import (
    FitsCubeDataset,
    FitsImageDataset,
    FitsTensorDataset,
    FitsTensorIterableDataset,
)
from torchfits.data.datasets import _label_tensor


@pytest.fixture
def stamps(tmp_path: Path) -> list[str]:
    paths = []
    for i in range(10):
        p = tmp_path / f"s{i}.fits"
        torchfits.write(str(p), torch.full((4, 5), float(i)), overwrite=True)
        paths.append(str(p))
    return paths


def _same(a: object, b: object) -> bool:
    if isinstance(a, tuple):
        return isinstance(b, tuple) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_same(a[k], b[k]) for k in a)
        )
    assert torch.is_tensor(a) and torch.is_tensor(b)
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def _double(x: torch.Tensor) -> torch.Tensor:
    return x * 2


@pytest.mark.parametrize(
    "factory",
    [
        lambda p: FitsImageDataset(p, hdu=0),
        lambda p: FitsImageDataset(p, hdu=0, labels=list(range(10))),
        lambda p: FitsImageDataset(p, hdu=0, return_label=False, transform=_double),
        lambda p: FitsTensorDataset(p, hdu=0, labels=list(range(10))),
        lambda p: FitsCubeDataset(p, hdu=0, slice_index=1),
        lambda p: FitsImageDataset(p, hdu=[0, 0], ivar_hdu=[0, 0]),
    ],
    ids=["image", "labels", "transform", "tensor", "cube", "companions"],
)
def test_batched_fetch_returns_the_per_item_items(stamps, factory) -> None:
    ds = factory(stamps)
    indices = [3, 0, 9, -1, 3]
    first = ds.__getitems__(indices)  # cold: goes through __getitem__
    again = ds.__getitems__(indices)  # warm: the fast path where it applies
    expect = [ds[i] for i in indices]
    for got in (first, again):
        assert len(got) == len(expect)
        assert all(_same(a, b) for a, b in zip(got, expect))
    assert len(list(DataLoader(ds, batch_size=4))) == 3


def test_batched_fetch_hands_remote_and_overridden_items_to_getitem(
    stamps, monkeypatch
) -> None:
    from torchfits.data import datasets

    ds = FitsImageDataset(stamps, hdu=0, return_label=False)
    ds.__getitems__([0, 1])  # warm: every file local
    seen: list[str] = []
    real = datasets._read_item

    def spy(dataset, idx, load):
        seen.append(dataset.files[idx])
        if dataset.files[idx].startswith("https://"):
            return torch.zeros(1, 4, 5)
        return real(dataset, idx, load)

    monkeypatch.setattr(datasets, "_read_item", spy)
    ds.files[1] = "https://example.invalid/s1.fits"  # edited in place
    got = ds.__getitems__([0, 1, 2])
    assert seen == ["https://example.invalid/s1.fits"]
    assert torch.equal(got[1], torch.zeros(1, 4, 5)) and got[2][0, 0, 0] == 2

    class Shifted(FitsImageDataset):
        def __getitem__(self, idx):
            return super().__getitem__(idx) + 1

    shifted = Shifted(stamps, hdu=0, return_label=False)
    shifted.__getitems__([0])
    assert shifted.__getitems__([4])[0][0, 0, 0] == 5


def test_labels_are_the_same_tensors() -> None:
    import numpy as np

    for value in (0, 7, -3, 2**62 + 1, np.int64(5), True):
        a, b = _label_tensor(value), torch.tensor(value, dtype=torch.long)
        assert a.dtype == b.dtype == torch.long and a.shape == b.shape == ()
        assert torch.equal(a, b)


def test_iterable_dataset_single_hdu_payloads_unchanged(stamps) -> None:
    it = FitsTensorIterableDataset(
        stamps, hdu=0, add_channel_dim=True, labels=list(range(10))
    )
    items = list(it)
    mapped = FitsTensorDataset(
        stamps, hdu=0, add_channel_dim=True, labels=list(range(10))
    )
    got = sorted(((int(y), x) for x, y in items), key=lambda t: t[0])
    for (label, x), i in zip(got, range(10)):
        assert label == i and _same(x, mapped[i][0])


class _Resp:
    def __init__(self, body: bytes):
        self.status = 200
        self.headers = {"Content-Length": str(len(body)), "ETag": '"e"'}
        self._body = body

    def read(self, n: int = -1) -> bytes:
        out, self._body = self._body[:n], self._body[n:]
        return out

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_batched_fetch_reads_remote_items_without_getitem(
    tmp_path, stamps, monkeypatch
) -> None:
    """A remote item resolves its cached copy, then is read like a local one:
    the same items as ``__getitem__``, without its payload dispatch, and a
    warm batch fetches nothing."""
    import torchfits._sources.http as http_source
    from torchfits.data import datasets

    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    blobs = {Path(p).name: Path(p).read_bytes() for p in stamps}
    fetched: list[str] = []

    def fake(url, *, headers=None, timeout=None):
        fetched.append(url)
        return _Resp(blobs[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(http_source, "http_open", fake)
    urls = [f"https://example.test/{Path(p).name}" for p in stamps]
    ds = FitsImageDataset(urls, hdu=0, return_label=False)
    indices = [3, 0, 9, 3]
    cold = ds.__getitems__(indices)
    expect = [ds[i] for i in indices]
    dispatched: list[str] = []
    real = datasets._load_image_payload

    def spy(path, **kwargs):
        dispatched.append(path)
        return real(path, **kwargs)

    monkeypatch.setattr(datasets, "_load_image_payload", spy)
    fetched.clear()
    warm = ds.__getitems__(indices)
    assert fetched == [] and dispatched == []
    for got in (cold, warm):
        assert all(_same(a, b) for a, b in zip(got, expect))
    assert [t[0, 0, 0].item() for t in warm] == [3.0, 0.0, 9.0, 3.0]
