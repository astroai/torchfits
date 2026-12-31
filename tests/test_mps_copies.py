"""Copies to MPS have to wait: PyTorch 2.12 does not hold what they read from.

With 1.4.2 and PyTorch 2.12 on a Mac, up to 113 of 120 images from ``make_loader`` had
the numbers of others, and so had most columns from ``scan_torch``.
"""

from __future__ import annotations

import pytest
import torch

import torchfits
from torchfits import table
from torchfits._io_engine import device as _device
from torchfits.data import FitsImageDataset, make_loader, prefetch

COUNT = 120


def test_what_does_not_wait_for_a_copy(monkeypatch):
    asked = []

    def to(self, *_args, non_blocking=False, **_more):
        asked.append(non_blocking)
        return self

    monkeypatch.setattr(torch.Tensor, "to", to)
    large = torch.ones(300_000)
    for device, may_go_on in (("mps", False), ("mps:0", False), ("cuda", True)):
        numbers = torch.ones(3)
        _device.to_device(numbers, device, non_blocking=True)
        _device.batch_to_device([numbers], device)
        _device.batch_to_device([numbers, numbers], device)
        _device.batch_to_device([large, large], device)
        _device.move_table_columns({"A": numbers}, device, non_blocking=True)
        prefetch.batch_to({"A": [numbers, (numbers,)]}, device)
        assert len(asked) == 8 and set(asked) == {may_go_on}, device
        asked.clear()
    # Nothing says when a copy to the CPU has arrived.
    _device.to_device(torch.ones(3, device="meta"), "cpu", non_blocking=True)
    assert asked == [False]


needs_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs MPS"
)


@needs_mps
@pytest.mark.parametrize("batch_size", [1, 8])
def test_images_reach_mps_with_their_own_numbers(tmp_path, batch_size):
    paths = [str(tmp_path / f"{n}.fits") for n in range(COUNT)]
    for n, path in enumerate(paths):
        torchfits.write(path, torch.full((512, 512), float(n)))
    dataset = FitsImageDataset(paths, return_label=False)
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False, device="mps")
    images = [image for batch in loader for image in batch]
    assert [n for n, image in enumerate(images) if (image != n).any()] == []
    images = [
        image
        for k in range(0, COUNT, batch_size)
        for image in torchfits.read_batch(paths[k : k + batch_size], device="mps")
    ]
    assert [n for n, image in enumerate(images) if (image != n).any()] == []


@needs_mps
def test_rows_reach_mps_with_their_own_numbers(tmp_path):
    path = str(tmp_path / "t.fits")
    numbers = torch.arange(4_000_000, dtype=torch.int32)
    table.write(path, {"A": numbers})
    chunks = list(table.scan_torch(path, batch_size=10_000, device="mps"))
    assert torch.equal(torch.cat([chunk["A"].cpu() for chunk in chunks]), numbers)
