"""Each process of a distributed run gets its own part of an iterable dataset, whoever
has started it, and whichever way its workers start."""

import multiprocessing
import pickle

import pytest
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

import torchfits
from torchfits.data import FitsImageIterableDataset, FitsTableIterableDataset

VARIABLES = {name for pair in torchfits.data.datasets._RANK_VARIABLES for name in pair}
VARIABLES |= {"SLURM_NTASKS", "SLURM_NPROCS"}


@pytest.fixture(autouse=True)
def alone(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def files(tmp_path):
    names = [str(tmp_path / f"{n}.fits") for n in range(12)]
    for n, name in enumerate(names):
        torchfits.write(name, torch.full((2, 2), float(n)))
    return names


def numbers(loader):
    return [int(x) for batch in loader for x in batch.reshape(len(batch), -1)[:, 0]]


@pytest.fixture
def in_group(monkeypatch):
    """Rank 1 of 2. A worker of `spawn` or `forkserver` knows nothing of that, just as it
    has no process group."""
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    # A task of Slurm that starts one process for each GPU.
    for name in ("SLURM_NTASKS", "SLURM_STEP_NUM_TASKS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("SLURM_PROCID", "0")


FRESH = [how for how in multiprocessing.get_all_start_methods() if how != "fork"]


@pytest.mark.parametrize("how", FRESH)
def test_a_fresh_worker_knows_the_process_group(files, in_group, how):
    """It did not, so each rank read all samples."""
    images = FitsImageIterableDataset(files)
    assert numbers(DataLoader(images, 2)) == list(range(1, 12, 2))
    loader = DataLoader(images, 2, num_workers=2, multiprocessing_context=how)
    assert sorted(numbers(loader)) == list(range(1, 12, 2))


def test_a_fresh_worker_reads_the_rows_of_its_rank(tmp_path, in_group):
    path = str(tmp_path / "table.fits")
    torchfits.table.write(path, {"A": torch.arange(32)})
    rows = FitsTableIterableDataset(path, as_batches=True)
    loader = DataLoader(rows, None, num_workers=1, multiprocessing_context="spawn")
    assert [int(n) for chunk in loader for n in chunk["A"]] == list(range(16, 32))


def test_a_copy_for_later_has_no_rank(files, in_group, monkeypatch):
    """Whoever reads it later belongs to another group, or to none."""
    later = pickle.loads(pickle.dumps(FitsImageIterableDataset(files)))
    monkeypatch.undo()
    assert numbers(DataLoader(later, 2)) == list(range(12))


@pytest.mark.parametrize(
    "variables, part",
    [
        ({}, (0, 1)),
        ({"RANK": "1", "WORLD_SIZE": "4"}, (1, 4)),
        ({"OMPI_COMM_WORLD_RANK": "2", "OMPI_COMM_WORLD_SIZE": "4"}, (2, 4)),
        ({"PMI_RANK": "3", "PMI_SIZE": "4"}, (3, 4)),
        # With srun.
        (
            {"SLURM_PROCID": "2", "SLURM_NTASKS": "3", "SLURM_STEP_NUM_TASKS": "3"},
            (2, 3),
        ),
        # The script of a job for four tasks. It read a quarter of the samples.
        ({"SLURM_PROCID": "0", "SLURM_NTASKS": "4"}, (0, 1)),
        # mpirun in a job on two computers, where Slurm knows one process on each.
        (
            {
                "OMPI_COMM_WORLD_RANK": "5",
                "OMPI_COMM_WORLD_SIZE": "8",
                "SLURM_PROCID": "1",
                "SLURM_STEP_NUM_TASKS": "2",
            },
            (5, 8),
        ),
        ({"LOCAL_RANK": "1", "WORLD_SIZE": "2"}, (1, 2)),
        ({"RANK": "", "WORLD_SIZE": "2"}, (0, 1)),
        ({"RANK": "0"}, (0, 1)),
    ],
)
def test_who_says_the_rank(files, monkeypatch, variables, part):
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    rank, world_size = part
    images = FitsImageIterableDataset(files)
    assert numbers(DataLoader(images, 2)) == list(range(rank, 12, world_size))
    images = FitsImageIterableDataset(files, rank=1, world_size=3)
    assert numbers(DataLoader(images, 2)) == list(range(1, 12, 3))


def test_a_rank_without_its_world(files, monkeypatch):
    with pytest.raises(ValueError, match="0 <= rank < world_size"):
        list(FitsImageIterableDataset(files, rank=1))
    monkeypatch.setenv("RANK", "1")
    with pytest.raises(ValueError, match="0 <= rank < world_size"):
        list(FitsImageIterableDataset(files))
