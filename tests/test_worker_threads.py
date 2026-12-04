"""DataLoader workers share the CPUs: torchfits' native threads per worker.

PyTorch runs each DataLoader worker with one intra-op thread. torchfits'
datasets cap the native pool in a worker at its share of the CPUs the process
may use, and leave an explicit ``TORCHFITS_NUM_THREADS`` and the main process
alone.
"""

from __future__ import annotations

import multiprocessing as mp

import pytest
import torch
from torch.utils.data import DataLoader

import torchfits
from torchfits import _core
from torchfits.data import FitsImageDataset, FitsImageIterableDataset


@pytest.fixture()
def files(tmp_path):
    paths = []
    for i in range(4):
        p = tmp_path / f"f{i}.fits"
        torchfits.write(str(p), torch.full((8, 8), float(i)))
        paths.append(str(p))
    return paths


def _limit_of_this_process(_batch):
    return _core.thread_limit()


def _worker_limits(ds, workers):
    loader = DataLoader(
        ds,
        batch_size=1,
        num_workers=workers,
        collate_fn=_limit_of_this_process,
        multiprocessing_context=mp.get_context("fork"),
    )
    return set(loader)


@pytest.mark.parametrize("dataset", [FitsImageDataset, FitsImageIterableDataset])
def test_a_worker_decodes_on_its_share_of_the_cpus(files, monkeypatch, dataset):
    monkeypatch.delenv("TORCHFITS_NUM_THREADS", raising=False)
    before = _core.thread_limit()
    kwargs = {"return_label": False} if dataset is FitsImageDataset else {}
    ds = dataset(files, hdu=0, **kwargs)
    assert _worker_limits(ds, 2) == {max(1, _core.usable_cpus() // 2)}
    # The main process keeps its own setting.
    assert _core.thread_limit() == before
    list(DataLoader(ds, batch_size=1, num_workers=0))
    assert _core.thread_limit() == before


def test_an_explicit_thread_count_is_left_alone(files, monkeypatch):
    monkeypatch.setenv("TORCHFITS_NUM_THREADS", "3")
    ds = FitsImageDataset(files, hdu=0, return_label=False)
    assert _worker_limits(ds, 2) == {_core.thread_limit()}
