"""Example: random cutouts streamed from large mosaics, staged when remote.

``FitsStagedCutoutIterableDataset`` walks a list of mosaics (local paths or
remote URLs), opens each with ``open_subset_reader`` and yields
``cutouts_per_file`` random stamps from it, so no mosaic is read in full.
For remote URLs it also downloads the next mosaics in the background into
``staging_dir`` (default: a ``torchfits_staging`` folder under
``$SLURM_TMPDIR``, else ``$TMPDIR``, else the system temp directory) and,
with ``cleanup=True``, deletes each copy once its cutouts are consumed.

This demo uses four local 2000x2000 synthetic mosaics, so staging, prefetch
and cleanup have nothing to do: it shows the cutout stream, the shuffle
buffer that mixes stamps across mosaics, and a plain ``DataLoader``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from torch.utils.data import DataLoader

import torchfits

from torchfits.data import FitsStagedCutoutIterableDataset


def create_demo_mosaics(root_dir: Path, count: int = 3) -> list[str]:
    """Create simulated survey mosaic FITS files."""
    paths = []
    for i in range(count):
        path = root_dir / f"survey_mosaic_{i:02d}.fits"
        # Simulated 2000x2000 mosaic image
        data = np.random.randn(2000, 2000).astype(np.float32)
        torchfits.write(str(path), data, overwrite=True)
        paths.append(str(path))
    return paths


def main() -> None:
    print("--- torchfits Staged Cutout Extraction Demo ---")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        mosaics_dir = temp_path / "survey_archive"
        mosaics_dir.mkdir()
        staging_dir = temp_path / "local_scratch"
        staging_dir.mkdir()

        # 1. Create simulated survey mosaics
        mosaic_files = create_demo_mosaics(mosaics_dir, count=4)
        print(f"Created {len(mosaic_files)} simulated survey mosaics.")

        # 2. Instantiate FitsStagedCutoutIterableDataset
        # Each mosaic yields 10 random 128x128 cutout stamps before moving to the next.
        dataset = FitsStagedCutoutIterableDataset(
            paths=mosaic_files,
            cutouts_per_file=10,
            cutout_size=(128, 128),
            staging_dir=staging_dir,  # used only for remote URLs
            # Remote copies: True deletes each one once consumed, False keeps
            # them for the next epoch. Local inputs are never copied or deleted.
            cleanup=False,
            device="cpu",
            shuffle_files=True,
            shuffle_buffer_size=20,  # Mix cutouts across mosaics in-flight
        )

        # 3. Create PyTorch DataLoader
        loader = DataLoader(dataset, batch_size=8, num_workers=0)

        total_batches = 0
        total_samples = 0
        for batch_idx, batch in enumerate(loader):
            total_batches += 1
            total_samples += batch.shape[0]
            if batch_idx == 0:
                print(f"Batch 0 tensor shape: {batch.shape} (dtype: {batch.dtype})")

        print(
            f"Streamed {total_samples} cutout stamps in {total_batches} batches; "
            "no mosaic was read in full."
        )


if __name__ == "__main__":
    main()
