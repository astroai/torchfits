"""Hostile-input fuzzing of every read path (plan RE-1).

Small valid files (images, scaled and compressed images, binary, ASCII and
tile-compressed tables) are mutated -- truncated, given hostile structural
cards, corrupted data bytes, hostile heap and tile descriptors, ZTABLE
header and byte mutations -- and every mutant is read through every public
read path in a child interpreter (``_fuzz.run_files``). A mutant must be read
or refused with a documented error; a crash, a hang or any other exception
fails the test and keeps the input (``TORCHFITS_FUZZ_ARTIFACTS``).

Seeds and case counts are fixed for the PR lane; ``pixi run test-fuzz`` and
the nightly workflow scale them (see ``tests/_fuzz.py``).
"""

from __future__ import annotations

import _fuzz as fuzz
import pytest

pytestmark = pytest.mark.fuzz

# Mutants per (family, seed). One child run reads them all, so a seed costs
# one interpreter start plus ~0.05 s per mutant.
PER_SEED = {"hostile": 24, "ztable_header": 12, "ztable_bytes": 12}


@pytest.fixture(scope="module")
def bases(tmp_path_factory):
    return fuzz.make_bases(tmp_path_factory.mktemp("fuzz-bases"))


@pytest.mark.parametrize("family", sorted(fuzz.FAMILIES))
@pytest.mark.parametrize("seed", fuzz.seeds(2))
def test_hostile_inputs_are_refused_cleanly(bases, tmp_path, family, seed):
    fuzz.check_budget(f"hostile-{family}")
    paths = fuzz.mutants(family, bases, seed, PER_SEED[family], tmp_path)
    out = fuzz.run_files(paths, tmp_path)
    assert not out.problems, "\n\n".join(out.problems)
    # Every op ran on every mutant (a child that silently stopped early
    # would otherwise pass).
    assert len(out.records) == len(paths) * len(fuzz._ops(paths[0]))
