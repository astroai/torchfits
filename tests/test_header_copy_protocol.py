"""Header survives pickle / copy.copy / copy.deepcopy with its card list intact."""

from __future__ import annotations

import copy
import pickle

import pytest
import torch

import torchfits
from torchfits import Card, Header


def _header() -> Header:
    return Header(
        [
            ("OBJECT", "M31", "target"),
            ("EXPTIME", 30.0, "s"),
            ("HISTORY", "h1", ""),
            ("HISTORY", "h2", ""),
        ]
    )


EXPECTED = (
    Card("OBJECT", "M31", "target"),
    Card("EXPTIME", 30.0, "s"),
    Card("HISTORY", "h1", ""),
    Card("HISTORY", "h2", ""),
)


@pytest.mark.parametrize(
    "clone",
    [
        lambda h: pickle.loads(pickle.dumps(h)),
        copy.copy,
        copy.deepcopy,
    ],
    ids=["pickle", "copy", "deepcopy"],
)
def test_clone_keeps_cards_and_leaves_original_alone(clone):
    original = _header()
    twin = clone(original)
    assert type(twin) is Header
    assert twin.cards == EXPECTED
    assert dict(twin) == dict(original)
    assert original.cards == EXPECTED
    twin["NEW"] = 1
    twin.add_history("h3")
    assert original.cards == EXPECTED
    assert "NEW" not in original


def test_read_header_result_pickles(tmp_path):
    path = tmp_path / "h.fits"
    torchfits.write(str(path), torch.zeros(2, 2), header=_header(), overwrite=True)
    hdr = torchfits.read_header(str(path))
    back = pickle.loads(pickle.dumps(hdr))
    assert back.cards == hdr.cards
    assert back.get_history() == ["h1", "h2"]


def test_mutating_a_read_header_result_leaves_the_cache_alone(tmp_path):
    """read_header serves clones of one cached parse: a caller's edits to the
    returned header (mapping and card list) never reach the next read."""
    path = str(tmp_path / "cached.fits")
    torchfits.write(path, torch.zeros(2, 2), header=_header(), overwrite=True)
    first = torchfits.read_header(path)
    first["OBJECT"] = "M33"
    first["NEW"] = 1
    del first["EXPTIME"]
    first.add_history("h3")
    again = torchfits.read_header(path)
    assert again is not first
    assert again["OBJECT"] == "M31"
    assert again["EXPTIME"] == 30.0
    assert "NEW" not in again
    assert again.get_history() == ["h1", "h2"]
    assert copy.copy(again).cards == again.cards


def test_copy_method_returns_header_with_cards():
    original = _header()
    twin = original.copy()
    assert type(twin) is Header
    assert twin.cards == EXPECTED
    twin["NEW"] = 1
    assert "NEW" not in original


def test_ior_updates_cards_and_reaches_the_file(tmp_path):
    hdr = _header()
    alias = hdr
    hdr |= {"NEW": (1, "added")}
    assert hdr is alias
    assert hdr.card("NEW") == Card("NEW", 1, "added")
    path = tmp_path / "ior.fits"
    torchfits.write(str(path), torch.zeros(2, 2), header=hdr, overwrite=True)
    assert torchfits.read_header(str(path))["NEW"] == 1


@pytest.mark.parametrize("merge", [lambda h: h | {"X": 1}, lambda h: {"X": 1} | h])
def test_or_returns_header_with_all_cards(merge):
    original = _header()
    merged = merge(original)
    assert type(merged) is Header
    assert merged.card("X") == Card("X", 1, "")
    assert merged.get_history() == ["h1", "h2"]
    assert merged.card("OBJECT").comment == "target"
    assert "X" not in original


def test_a_header_built_from_a_headers_cards_holds_them_as_header_does():
    # The write boundary and the column realign build their headers from the
    # cards of a header without parsing each again: the cards and the
    # mapping, in its order, are Header(cards)'s.
    import random

    rng = random.Random(11)
    keys = ["OBJECT", "object", "EXPTIME", "HISTORY", "COMMENT", "", "TUNIT1"]
    values = ["a", "b", 1, 2.5, True, None, ""]
    for _ in range(2000):
        cards = [
            (rng.choice(keys), rng.choice(values), rng.choice(["", "c"]))
            for _ in range(rng.randint(0, 12))
        ]
        header = Header(cards)
        built = Header._from_cards(list(header.cards))
        assert built.cards == Header(list(header.cards)).cards == header.cards
        assert list(built.items()) == list(header.items()), cards
