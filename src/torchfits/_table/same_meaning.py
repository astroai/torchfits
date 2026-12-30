"""Whether columns of one name in several tables hold the same quantity.

Rows of several files become one table only if their numbers mean the same: a flux in
``mJy`` behind one in ``Jy``, or times from another reference date, are wrong without
a word. A card that is not there says nothing, except that FITS gives times without
one a meaning (UTC, seconds, MJD 0), and that a plane without a matrix is not rotated.
"""

from __future__ import annotations

import importlib
import re
from typing import Any, Mapping

from ..fits_schema import ColumnCard, column_card, columns_with_axes
from .time_columns import TimeAxis, _columns_by_name, _text, time_axis

# How the columns of an event list become places on the sky, one card for each column.
_PLACES = ("TCTYP", "TCUNI", "TCRPX", "TCRVL")
# The size of a pixel and the matrix, which columns share. The first two are one
# matrix with another name, and the size of the pixels is a factor of it.
_TURNS, _DELTAS = ("TP", "TPC"), ("TC", "TCD")
# A frame for this column alone, and the pole of its projection.
_OF_FRAME, _POLES = ("RADE", "EQUI"), ("LONP", "LATP")
# The same as the first ones for the axes of images or spectra in the cells.
_OF_CELLS = re.compile(
    r"[1-9][0-9]?(?:CTYP?|CUNI?|CRPX?|CRVL?|CDLT|CDE|CROT|PC|CD|PV|V)\Z"
)
# What says how the numbers of a time column count, next to its unit.
_TIMES = ("TCTYP", "TRPOS")
_ALL_STEMS = frozenset(
    (*_PLACES, *_TURNS, *_DELTAS, *_OF_FRAME, *_POLES, *_TIMES)
    + ("TUNIT", "TCDLT", "TCROT")
)
_ALL_TIMES = (
    *("TIMESYS", "TREFPOS", "TIMEUNIT", "TIMEZERO", "TIMEOFFS", "MJDREF", "MJDREFI"),
    *("MJDREFF", "JDREF", "JDREFI", "JDREFF", "DATEREF", "BJDREFI", "BJDREFF"),
)
_FRAMES = ("RADESYS", "RADECSYS", "EQUINOX")
# Coordinates that count from an equinox or another direction of their frame.
_IN_A_FRAME = ("RA--", "DEC-", "ELON", "ELAT")
# Days. A single MJDREF is a number of 64 bits, which has steps of 0.6 microseconds,
# and other files have the same date as MJDREFI and MJDREFF.
_SAME_DATE = 1e-11
# One factor of a unit: a name or 10, with or without a power.
_FACTOR = re.compile(r"([A-Za-z%]+|10(?=\*\*|\^|[+-]))(?:\*\*|\^)?\(?([+-]?\d+)?\)?")
# As files spell the units of times, too.
_OTHER_NAMES = {
    **{"sec": "s", "second": "s", "seconds": "s", "minute": "min", "minutes": "min"},
    **{"hr": "h", "hour": "h", "hours": "h", "day": "d", "days": "d", "yr": "a"},
}
# Light curves of Kepler and TESS: "BJD - 2454833" and "BJD - 2457000, days".
_DATE_IN_UNIT = re.compile(r"([A-Z]*JD\s*-\s*[\d.]+)\s*,?\s*d(?:ays?)?")


class Meanings:
    """What a header says about its columns."""

    def __init__(self, header: Mapping[str, Any]) -> None:
        self.header = header
        self.columns = _columns_by_name(header)
        self._cards: dict[int, dict[ColumnCard, Any]] = {}
        with_axes = columns_with_axes(header)
        for key in header:
            about = column_card(str(key).upper(), with_axes)
            if about is None or about.rest[-1:].isalpha():
                continue  # another description of the same places has a letter
            if about.stem in _ALL_STEMS or _OF_CELLS.match(about.stem):
                for column in about.columns:
                    self._cards.setdefault(column, {})[about] = header[key]
        self._names = {n: name for name, n in self.columns.items()}
        keys = (*_ALL_TIMES, *_FRAMES)
        self._all = tuple(repr(header.get(key)) for key in keys)

    def of(self, name: str) -> Any:
        """All that can matter for a column, to know at once which tables say the same.
        None if there is no such column."""
        column = self.columns.get(name)
        if column is None:
            return None
        said = [
            (
                about.stem,
                # The number of a second column says which one, as its name does.
                about.rest if len(about.columns) == 1 else "",
                *map(self._names.get, about.columns),
                repr(value),
            )
            for about, value in self._cards.get(column, {}).items()
        ]
        return self._all, repr(sorted(said, key=repr))

    def card(self, stem: str, name: str) -> Any:
        return self.header.get(f"{stem}{self.columns[name]}")

    def times(self, name: str) -> TimeAxis | None:
        """How the times of the column count, by the usual names of its unit."""
        header = dict(self.header)
        for key in ("TIMEUNIT", f"TUNIT{self.columns[name]}"):
            unit = (_text(header.get(key)) or "").lower()
            if unit in _OTHER_NAMES:
                header[key] = _OTHER_NAMES[unit]
        return time_axis(header, name)

    def matrix(self, name: str) -> dict[str, float] | None:
        """By how much the place on this axis changes for each pixel in a column. None
        if this is no axis of a plane, or its cards are no numbers."""
        if self.card("TCRVL", name) is None:
            return None
        column, names = self.columns[name], self._names
        size = self.card("TCDLT", name)
        turns: dict[str, Any] = {name: 1.0}
        deltas: dict[str, Any] = {}
        for about, value in self._cards[column].items():
            if about.stem not in _TURNS + _DELTAS:
                continue
            row, other = about.columns
            if row == column and other in names:
                into = turns if about.stem in _TURNS else deltas
                into[names[other]] = value
        try:
            if deltas:
                return {key: float(value) for key, value in deltas.items()}
            by = 1.0 if size is None else float(size)
            return {key: by * float(value) for key, value in turns.items()}
        except (TypeError, ValueError):
            return None

    def cells(self, name: str) -> dict[str, Any]:
        """What places the pixels have that a cell of this column holds."""
        cards = self._cards.get(self.columns[name], {})
        return {
            f"{about.stem}n{about.rest}": value
            for about, value in cards.items()
            if value is not None and _OF_CELLS.match(about.stem)
        }

    def frame(self, column: str) -> tuple[str, float | None] | None:
        """The frame of places on the sky, and its equinox. None if nothing says it."""
        get = self.header.get
        name = self.card("RADE", column) or get("RADESYS") or get("RADECSYS")
        equinox = self.card("EQUI", column) or get("EQUINOX")
        try:
            year = None if equinox is None else float(equinox)
        except (TypeError, ValueError):
            return None
        if name is None and year is None:
            return None
        if name is None:  # as FITS has it
            name = "FK4" if year is not None and year < 1984 else "FK5"
        known = str(name).strip().upper()
        usual = {"FK4": 1950.0, "FK4-NO-E": 1950.0, "FK5": 2000.0}.get(known)
        return known, usual and (year or usual)


def difference(here: Meanings, there: Meanings, name: str) -> str | None:
    """What sets the column *name* of the table *here* apart from the one *there*, as
    ``"is in Jy, but in mJy"``. None if nothing does, or if one of them has no such
    column."""
    if name not in here.columns or name not in there.columns:
        return None
    unit, unit_there = (_text(it.card("TUNIT", name)) for it in (here, there))
    if unit and unit_there and not is_same_unit(unit, unit_there):
        return f"is in {unit}, but in {unit_there}"
    try:
        axis, axis_there = here.times(name), there.times(name)
    except ValueError:  # nobody can read them, but they can say the same
        return _other_words_for_times(here, there, name)
    if axis is not None or axis_there is not None:
        if axis is None or axis_there is None or not _is_same_time(axis, axis_there):
            return f"holds {axis or 'no times'}, but {axis_there or 'no times'}"
        return None
    return _other_places(here, there, name)


def _other_words_for_times(here: Meanings, there: Meanings, name: str) -> str | None:
    pairs = [(key, key) for key in _ALL_TIMES]
    pairs += [
        (f"{stem}{here.columns[name]}", f"{stem}{there.columns[name]}")
        for stem in _TIMES
    ]
    for key, key_there in pairs:
        value, value_there = here.header.get(key), there.header.get(key_there)
        if None not in (value, value_there) and not _is_same(value, value_there):
            return f"has {key} = {value!r}, but {key_there} = {value_there!r}"
    return None


def _other_places(here: Meanings, there: Meanings, name: str) -> str | None:
    column, column_there = here.columns[name], there.columns[name]
    matrices = here.matrix(name), there.matrix(name)
    # Without a matrix, the angle says how the plane is turned: 0 if nothing does.
    is_plane = None not in matrices
    turned = ("TCROT",) if is_plane else ("TCDLT", "TCROT")
    for stem in (*_PLACES, *turned, *_POLES):
        value, value_there = here.card(stem, name), there.card(stem, name)
        if stem == "TCROT" and is_plane and value is not value_there:
            value, value_there = value or 0.0, value_there or 0.0
        if None not in (value, value_there) and not _is_same(value, value_there):
            told = f"{stem}{column} = {value!r}"
            return f"has {told}, but {stem}{column_there} = {value_there!r}"
    if is_plane and not _is_same_matrix(*matrices):
        told, told_there = (
            ", ".join(f"{size:.10g} for {key}" for key, size in (matrix or {}).items())
            for matrix in matrices
        )
        return f"has pixels of the size {told}, but {told_there}"
    cells, cells_there = here.cells(name), there.cells(name)
    for key in cells.keys() & cells_there.keys():
        if not _is_same(cells[key], cells_there[key]):
            told = f"{key} = {cells[key]!r}"
            return f"has cells with {told}, but with {key} = {cells_there[key]!r}"
    kinds = [here.card("TCTYP", name)]
    kinds += [value for key, value in cells.items() if "CTY" in key]
    in_a_frame = any(
        str(kind or "").strip().upper().startswith(_IN_A_FRAME) for kind in kinds
    )
    frame, frame_there = here.frame(name), there.frame(name)
    if in_a_frame and None not in (frame, frame_there):
        if frame != frame_there:
            told, told_there = (
                " ".join(str(part) for part in one or () if part)
                for one in (frame, frame_there)
            )
            return f"has places in {told}, but in {told_there}"
    return None


def _is_same_matrix(one: Any, other: Any) -> bool:
    largest = max(map(abs, [*one.values(), *other.values()]))
    return all(
        abs(one.get(key, 0.0) - other.get(key, 0.0)) <= 1e-9 * largest
        for key in one.keys() | other.keys()
    )


def is_same_unit(one: str, other: str) -> bool:
    """Whether two texts name one unit: ``erg/s/cm2`` is ``erg s-1 cm**-2``. If they
    have other names in them, astropy decides, if it is there."""
    one, other = (_DATE_IN_UNIT.sub(r"\1", unit) for unit in (one, other))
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
        name = _OTHER_NAMES.get(name, name)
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
