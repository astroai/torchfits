"""``written_values`` and ``written_keys`` find a keyword in every key
spelling the native writers write as it, in one pass over the keys however
many keywords are asked for.

The reference below is the plain scan: each card in order, the first card of
each upper-cased spelling, the last spelling of a keyword winning (the
replay updates the keyword in place).
"""

import random
import time

import pytest

from torchfits import Header
from torchfits._hdu.card import written_key_name, written_keys, written_values

_SPELLINGS = [
    "BITPIX",
    "bitpix",
    "BITPIX  ",
    "HIERARCH BITPIX",
    "ZBITPIX",
    "BZERO",
    "bzero",
    "Bzero  ",
    "HIERARCH  BZERO",
    "BZERO_X",
    "BSCALE",
    "BLANK",
    "Blank",
    "ZBLANK",
    "TZERO1",
    "tzero1",
    "HIERARCH TZERO1",
    "TZERO10",
    "EXTNAME",
    "extname",
    "OBJECT",
    "HISTORY",
    "COMMENT",
    "",
    "bſcale",
    "bzero\xa0",
    "\xa0BLANK",
    "BITPIX\t",
    "TZERO2",
    "TZERO29",
    "tzero30",
    "HIERARCH TZERO3",
    "TZERO300",
]

_NAMES = [
    frozenset({"BITPIX"}),
    frozenset({"BLANK", "BZERO"}),
    frozenset({"BSCALE", "BZERO", "BLANK"}),
    frozenset({"TZERO1", "TZERO10"}),
    frozenset({"EXTNAME"}),
    frozenset(f"TZERO{n}" for n in range(1, 31)),
    frozenset({"BITPIX", "EXTNAME", "TZERO1"}),
]


def _scanned_values(entries, names):
    seen, out = set(), {}
    for key, value in entries:
        if key in ("COMMENT", "HISTORY", "") or not (
            key.isascii() and key.isprintable()
        ):
            # Commentary cards hold no keyword; the writers refuse a key
            # that is not printable ASCII ("bſcale" upper-cases to BSCALE).
            continue
        spelled = key.upper()
        if spelled in seen:
            continue
        seen.add(spelled)
        name = written_key_name(key)
        if name in names:
            out[name] = value
    return out


def _random_cards(rng):
    keys = rng.choices(_SPELLINGS, k=rng.randint(0, 12))
    return [(key, rng.randint(-5, 5), "") for key in keys]


@pytest.mark.parametrize("seed", range(40))
def test_header_lookups_match_a_scan_of_every_card(seed):
    rng = random.Random(seed)
    for _ in range(25):
        header = Header(_random_cards(rng))
        entries = [(card.key, card.value) for card in header.cards]
        for names in _NAMES:
            assert written_values(header, names) == _scanned_values(entries, names)
            assert written_keys(header, names) == [
                key for key in header if written_key_name(key) in names
            ]


@pytest.mark.parametrize("seed", range(40))
def test_dict_lookups_match_a_scan_of_every_key(seed):
    rng = random.Random(seed)
    for _ in range(25):
        header = dict((key, value) for key, value, _ in _random_cards(rng))
        for names in _NAMES:
            assert written_values(header, names) == _scanned_values(
                header.items(), names
            )
            assert written_keys(header, names) == [
                key for key in header if written_key_name(key) in names
            ]


def test_a_keyword_held_once_is_read_from_its_own_key():
    header = Header([("BITPIX", 16, ""), ("OBJECT", "M31", ""), ("ZBITPIX", 32, "")])
    assert written_values(header, frozenset({"BITPIX"})) == {"BITPIX": 16}
    assert written_keys(header, frozenset({"BITPIX", "BLANK"})) == ["BITPIX"]
    assert written_values({1: "x", "BLANK": 3}, frozenset({"BLANK"})) == {"BLANK": 3}


@pytest.mark.parametrize(
    ("key", "name"),
    [
        ("bzero", "BZERO"),
        ("BZERO   ", "BZERO"),
        ("  bzero", "BZERO"),
        ("HIERARCH BZERO", "BZERO"),
        ("hierarch   bzero ", "BZERO"),
        ("HIERARCH ESO DET DIT", "ESO DET DIT"),
        ("HIERARCH", "HIERARCH"),
        (7, "7"),
    ],
)
def test_written_key_name_is_the_keyword_the_writers_write(key, name):
    assert written_key_name(key) == name


@pytest.mark.parametrize(
    "key",
    ["bſcale", "bzero\xa0", "\xa0bzero", "bzero\x1c", "BITPIX\t", "HIERARCH\tBZERO"],
)
def test_a_key_that_is_not_printable_ascii_names_no_keyword(key):
    # str.strip and str.upper read "bſcale" as BSCALE and strip a no-break
    # space or a control character: the writers refuse such a key, but the
    # helpers took it for the scale card and dropped it unchecked.
    assert written_key_name(key) == key
    names = frozenset({"BSCALE", "BZERO", "BITPIX"})
    assert written_keys({key: 2}, names) == []
    assert written_values({key: 2}, names) == {}


def test_a_key_with_a_line_break_does_not_shift_the_others():
    header = {"A\nB": 1, "BZERO": 5, "OBJECT": "M31", "bscale": 2}
    names = frozenset({"BZERO", "BSCALE"})
    assert written_keys(header, names) == ["BZERO", "bscale"]
    assert written_values(header, names) == {"BZERO": 5, "BSCALE": 2}


def _best(fn, repeat=7):
    best = float("inf")
    for _ in range(repeat):
        started = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - started)
    return best


@pytest.mark.parametrize("lookup", [written_keys, written_values])
def test_a_lookup_of_keywords_sharing_one_letter_reads_few_keys(lookup):
    # TSCAL1 and TZERO1 share only "T": the keys were read one by one for
    # every key that holds a T, ten times the cost of looking for TZERO1.
    header = Header(
        [
            (f"{prefix}{n}", "x", "")
            for n in range(1, 1000)
            for prefix in ("TTYPE", "TFORM", "TUNIT")
        ]
        + [("TZERO1", 0, "")]
    )
    pair = frozenset({"TSCAL1", "TZERO1"})
    one = frozenset({"TZERO1"})
    assert lookup(header, pair) == (
        ["TZERO1"] if lookup is written_keys else {"TZERO1": 0}
    )
    ratio = _best(lambda: lookup(header, pair)) / _best(lambda: lookup(header, one))
    assert ratio < 4, ratio


@pytest.mark.parametrize("lookup", [written_keys, written_values])
def test_a_lookup_of_many_keywords_reads_the_keys_once(lookup):
    # A wide table asks for TZERO1 ... TZEROn. One str.count per keyword
    # over the keys of a large header cost each such table write
    # milliseconds: 999 keywords took about 400 times as long as one.
    header = Header(
        [(f"HIERARCH ESO INS DET{i:04d} PARAM NAME", i, "") for i in range(1200)]
        + [("TZERO1", 0, ""), ("tzero7", 5, "")]
    )
    many = frozenset(f"TZERO{n}" for n in range(1, 1000))
    one = frozenset({"TZERO1"})
    assert lookup(header, many) == (
        ["TZERO1", "tzero7"] if lookup is written_keys else {"TZERO1": 0, "TZERO7": 5}
    )
    ratio = _best(lambda: lookup(header, many)) / _best(lambda: lookup(header, one))
    assert ratio < 30, ratio
