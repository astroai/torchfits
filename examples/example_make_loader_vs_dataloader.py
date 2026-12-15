"""Example: ``make_loader`` vs a plain ``torch.utils.data.DataLoader``.

Both wrap the same ``FitsImageDataset``; ``make_loader`` supplies torchfits'
collation and map-style shuffle defaults on top of ``DataLoader``. With
shuffling off, the two yield the same batches.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import torchfits

from torchfits.data import FitsImageDataset, fits_collate_fn, make_loader


def _write_tiny_files(data_dir: Path, n: int = 4) -> None:
    rng = np.random.default_rng(0)
    for i in range(n):
        data = rng.random((16, 16)).astype(np.float32)
        torchfits.write(data_dir / f"tiny_{i:02d}.fits", data, overwrite=True)


def main() -> int:
    data_dir = Path(tempfile.mkdtemp(prefix="torchfits_loader_cmp_"))
    try:
        _write_tiny_files(data_dir)
        dataset = FitsImageDataset(str(data_dir / "*.fits"), hdu=0)
        print(f"dataset: n={len(dataset)}")

        plain = DataLoader(dataset, batch_size=2, collate_fn=fits_collate_fn)
        plain_images, plain_labels = next(iter(plain))
        print(
            f"plain DataLoader: batch images={tuple(plain_images.shape)} "
            f"labels={plain_labels.tolist()}"
        )

        # make_loader shuffles map-style datasets by default; turn it off here
        # so the first batch can be compared with the plain DataLoader's.
        loader = make_loader(dataset, batch_size=2, shuffle=False)
        images, labels = next(iter(loader))
        print(
            f"make_loader: batch images={tuple(images.shape)} labels={labels.tolist()}"
        )
        same = torch.equal(images, plain_images) and torch.equal(labels, plain_labels)
        if not same:
            raise RuntimeError("make_loader and DataLoader disagree on the first batch")
        print("same first batch: True")
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
