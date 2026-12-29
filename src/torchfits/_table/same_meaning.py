"""Whether columns of one name in two tables hold the same quantity.

Rows of several files become one table only if their numbers mean the same: a flux in
``mJy`` behind one in ``Jy``, or times from another reference date, are wrong without
a word. A card that is not there says nothing, except that FITS gives times without
one a meaning (UTC, seconds, MJD 0).
"""

from __future__ import annotations

import importlib
import re
from typing import Any, Mapping

from .time_columns import TimeAxis, _columns_by_name, _text, time_axis

# How the columns of an event list become places on the sky, one card for each column.
_PLACES = ("TCTYP", "TCUNI", "TCRPX", "TCRVL", "TCDLT")
# What tells the meaning of times: one card of each for the table or the column.
_TIMES = (
    *("TIMESYS", "TIMEUNIT", "TREFPOS", "TIMEZERO", "TIMEOFFS"),
    *("MJDREF", "MJDREFI", "MJDREFF", "JDREF", "JDREFI", "JDREFF", "DATEREF"),
    *("BJDREFI", "BJDREFF"),
)
_TIMES_OF_COLUMN = ("TCTYP", "TCUNI", "TRPOS")
# Days. A single MJDREF is a number of 64 bits, which has steps of 0.6 microseconds,
# and other files have the same date as MJDREFI and MJDREFF.
_SAME_DATE = 1e-11
# One factor of a unit: a name or 10, with or without a power.
_FACTOR = re.compile(r"([A-Za-z%]+|10(?=\*\*|\^|[+-]))(?:\*\*|\^)?\(?([+-]?\d+)?\)?")


def difference(
    header: Mapping[str, Any], first: Mapping[str, Any], name: str
) -> str | None:
    """What sets the column *name* of the table with this *header* apart from the one
    of the table with the header *first*, as ``"is in Jy, but in mJy"``. None if
    nothing does, or if one of them has no such column."""
    here, there = _columns_by_name(header).get(name), _columns_by_name(first).get(name)
    if here is None or there is None:
        return None
    unit = _text(header.get(f"TUNIT{here}"))
    unit_there = _text(first.get(f"TUNIT{there}"))
    if unit and unit_there and not is_same_unit(unit, unit_there):
        return f"is in {unit}, but in {unit_there}"
    try:
        axis, axis_there = time_axis(header, name), time_axis(first, name)
    except ValueError:
        # Such as TUNITn = 'BJD - 2457000, days', in the light curves of TESS.
        return _other_card(header, first, _TIMES) or _other_card(
            header, first, _TIMES_OF_COLUMN, here, there
        )
    if axis is not None or axis_there is not None:
        if axis is None or axis_there is None or not _is_same_time(axis, axis_there):
            return f"holds {axis or 'no times'}, but {axis_there or 'no times'}"
        return None
    return _other_card(header, first, _PLACES, here, there)


def _other_card(
    header: Mapping[str, Any],
    first: Mapping[str, Any],
    keys: tuple[str, ...],
    here: Any = "",
    there: Any = "",
) -> str | None:
    """The first of the cards *keys*, with the number of the column behind them, that
    both headers have with another value."""
    for key in keys:
        value, value_there = header.get(f"{key}{here}"), first.get(f"{key}{there}")
        if None not in (value, value_there) and not _is_same(value, value_there):
            return f"has {key}{here} = {value!r}, but {key}{there} = {value_there!r}"
    return None


def is_same_unit(one: str, other: str) -> bool:
    """Whether two texts name one unit: ``erg/s/cm2`` is ``erg s-1 cm**-2``. If they
    have other names in them, astropy decides, if it is there."""
    if one == other or (_factors(one) or one) == (_factors(other) or other):
        return True
    try:
        unit = importlib.import_module("astropy.units").Unit
    except ImportError:
        return False
    readings: list[list[Any]] = [[], []]
    for text, found in zip((one, other), readings):
        for rules in ("fits", None):
            try:
                found.append(unit(text, format=rules))
            except Exception:  # not by these rules
                pass
    return any(bool(here == there) for here in readings[0] for there in readings[1])


def _factors(unit: str) -> dict[str, int] | None:
    """The powers of the names in a unit, or None if it has more than that."""
    powers: dict[str, int] = {}
    for part in re.split(r"(?=/)|(?<!\*)\*(?!\*)|[\s.]+", unit):
        sign = -1 if part.startswith("/") else 1
        part = part.lstrip("/").strip()
        if not part:
            continue
        match = _FACTOR.fullmatch(part)
        if match is None:
            return None
        name, power = match.groups()
        powers[name] = powers.get(name, 0) + sign * int(power or 1)
    return powers


def _is_same_time(one: TimeAxis, other: TimeAxis) -> bool:
    if one.scale != other.scale or one.unit != other.unit:
        return False
    if one.place and other.place and one.place[:8] != other.place[:8]:
        return False  # FITS compares the first eight characters
    if one.start is None or other.start is None:
        return one.start is other.start
    days = one.start[0] - other.start[0] + (one.start[1] - other.start[1])
    return abs(days) < _SAME_DATE


def _is_same(one: Any, other: Any) -> bool:
    if isinstance(one, str) or isinstance(other, str):
        return str(one).strip().upper() == str(other).strip().upper()
    return bool(abs(one - other) <= 1e-12 * max(abs(one), abs(other)))
