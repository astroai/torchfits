"""FITS header card — a single (key, value, comment) record."""

from __future__ import annotations

import functools
from typing import Any, NamedTuple, Sequence, Union


class Card(NamedTuple):
    key: str
    value: Any = None
    comment: str = ""

    @property
    def keyword(self) -> str:
        return self.key


# Text cards that carry no keyword value and are never continued.
_COMMENTARY_KEYS = frozenset({"COMMENT", "HISTORY", ""})


@functools.lru_cache(maxsize=4096)
def written_key_name(key: Any) -> str:
    """The keyword a card named *key* is written under.

    The native writers (``detail::sanitize_fits_key``) strip the blanks
    around a key, upper-case it and drop a leading ``HIERARCH`` token, so
    ``"bzero"``, ``"BZERO   "`` and ``"HIERARCH BZERO"`` all write the
    ``BZERO`` card. A check that picks cards by keyword compares this name.
    A key that is not printable ASCII names no keyword: the writers refuse
    it, so it comes back as given (``str.strip`` and ``str.upper`` read
    ``"bſcale"`` or ``"bzero\\xa0"`` as a scale card, which was then dropped
    unchecked). Cached: every write asks for each key of its header.
    """
    name = str(key)
    if not (name.isascii() and name.isprintable()):
        return name
    name = name.strip(" ").upper()
    if name.startswith("HIERARCH "):
        name = name[len("HIERARCH ") :].lstrip(" ")
    return name


def _common_prefix(names: Any) -> str:
    low, high = min(names), max(names)
    size = 0
    for a, b in zip(low, high):
        if a != b:
            break
        size += 1
    return str(low[:size])


def _plan_parts(names: frozenset[str]) -> tuple[str, ...]:
    """The text to look for in the keys, to find every key that writes one
    of the keywords *names*: their common prefix, or, for names that share
    less than five characters (``BSCALE`` and ``BZERO``), that of each group
    that shares five, so a common ``"B"`` does not read every key with a B.
    """
    prefix = _common_prefix(names)
    if len(prefix) >= 5 or len(names) == 1:
        return (prefix,)
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(name[:5], []).append(name)
    return tuple(_common_prefix(group) for group in groups.values())


_cached_plan_parts = functools.lru_cache(maxsize=128)(_plan_parts)


def _spelled(header: Any, names: frozenset[str]) -> list[tuple[Any, str]]:
    """``(key, keyword)`` for each key of *header*, in its order, that the
    writers write as one of the keywords *names*.

    A key that writes a keyword holds that keyword in its upper-cased
    spelling, so only the keys that hold the text ``_plan_parts`` gives are
    read: one pass over the keys, however many names (``TZERO1`` ...
    ``TZEROn``) are asked for. One ``str.count`` per name over every key cost
    each wide table write milliseconds. A keyword found once in the keys,
    and that as a key of its own, is that key alone, as in the usual header.
    """
    if not names or not header:
        return []
    try:
        text = "\n".join(header).upper()
    except TypeError:
        text = "\n".join(map(str, header)).upper()
    parts = _cached_plan_parts(names) if len(names) <= 16 else _plan_parts(names)
    found: dict[Any, tuple[int, str]] = {}
    rest = []
    for part in parts:
        at = text.find(part)
        if at < 0:
            continue
        if part in names and text.find(part, at + 1) < 0 and part in header:
            # No other key holds the keyword, nor a longer one it begins.
            found[part] = (at, part)
        else:
            rest.append(part)
    if rest:
        keys = list(header)
        if text.count("\n") != len(keys) - 1:
            # A key holds a line break, so the lines are not the keys.
            return [
                (key, name) for key in keys if (name := written_key_name(key)) in names
            ]
        for part in rest:
            pos = line = 0
            while True:
                hit = text.find(part, pos)
                if hit < 0:
                    break
                line += text.count("\n", pos, hit)
                key = keys[line]
                if key not in found:
                    name = written_key_name(key)
                    if name in names:
                        found[key] = (hit, name)
                end = text.find("\n", hit)
                if end < 0:
                    break
                pos, line = end + 1, line + 1
    return [
        (key, name)
        for key, (_, name) in sorted(found.items(), key=lambda item: item[1][0])
    ]


def written_keys(header: Any, names: frozenset[str]) -> list[Any]:
    """The keys of *header*, as spelled and in its order, that the writers
    write as one of the keywords *names* (:func:`written_key_name`).
    *header* is a Header or a dict."""
    return [key for key, _ in _spelled(header, names)]


def written_values(header: Any, names: frozenset[str]) -> dict[str, Any]:
    """The values the writers leave in the file for the keywords *names*.

    Keys compare as :func:`written_key_name`. The replay writes the first
    card of each key spelling, in card order, and updates its keyword in
    place, so of two spellings of one keyword (``"BSCALE  "`` or
    ``"bscale"`` then ``"BSCALE"``) the later one wins. *header* is a
    Header or a dict.
    """
    spellings: dict[str, list[Any]] = {}
    for key, name in _spelled(header, names):
        spellings.setdefault(name, []).append(key)
    out: dict[str, Any] = {}
    other: set[Any] = set()
    for name, keys in spellings.items():
        if keys == [name]:
            # The keyword's own spelling alone: its first card's value.
            out[name] = header[name]
        else:
            other.update(keys)
    if not other:
        return out
    cards = getattr(header, "cards", None)
    entries = cards if cards is not None else header.items()
    seen: set[str] = set()
    for entry in entries:
        key = entry[0]
        if key not in other:
            continue
        spelled = str(key)
        if spelled in seen:
            continue
        seen.add(spelled)
        out[written_key_name(key)] = entry[1]
    return out


def written_cards(cards: Sequence[Any]) -> list[Any]:
    """*cards* with each keyword once, as the writers leave it in the file.

    The replay writes the first card of each key spelling and the writer
    updates its keyword in place: a later spelling of a keyword
    (:func:`written_key_name`) gives the keyword's first card its value, and
    its comment unless that is empty, and keeps the first card's key and
    place. Commentary cards (COMMENT, HISTORY, CONTINUE, blank) are kept as
    they are. Cards are ``(key, value, comment)`` records and keep their type.
    """
    return [card for _name, card in named_written_cards(cards)]


def named_written_cards(cards: Sequence[Any]) -> list[tuple[str, Any]]:
    """:func:`written_cards`, each card with its :func:`written_key_name`."""
    out: list[tuple[str, Any]] = []
    first: dict[str, int] = {}
    # The later spellings of a keyword given in more than one (rare: a set
    # per keyword cost more than the merge on a header of thousands).
    later: dict[str, set[Any]] = {}
    for card in cards:
        key = card[0]
        name = written_key_name(key)
        if name in _COMMENTARY_KEYS or name == "CONTINUE":
            out.append((name, card))
            continue
        at = first.get(name)
        if at is None:
            first[name] = len(out)
            out.append((name, card))
            continue
        kept = out[at][1]
        if key == kept[0]:
            continue
        seen = later.setdefault(name, set())
        if key in seen:
            continue
        seen.add(key)
        out[at] = (name, type(kept)(kept[0], card[1], card[2] or kept[2]))
    return out


def _is_string_typed(key: str, value: str) -> bool:
    """Whether the header text parsers type ``value`` as ``str`` (_type_value).

    Cpp card triples carry untyped value strings (quoting already stripped),
    so CONTINUE target selection re-derives the typed-string test from
    ``fast_parse_header_cards``: numeric literals, ``T``/``F``, complex
    pairs and blank values are not string-typed, and a CONTINUE card after
    them is malformed (kept verbatim) instead of fused into an unrelated
    keyword.

    Only for a card that carries **no** ``&`` chain marker: the value alone
    cannot say whether the file quoted it, and a quoted ``'(1.5,2.5)'`` or
    ``'12345'`` is a string that merely *looks* numeric/complex. A trailing
    ``&`` settles that question on its own (only a quoted LONGSTRN field has
    one) and is handled by the caller as an unconditional chain signal.
    """
    from ..header_parser import _type_value

    return isinstance(_type_value(value.strip(), key)[0], str)


def _reassemble_longstr_cards(
    cards: Sequence[Union["Card", tuple[Any, ...]]],
) -> Union[list[Card], Sequence[Any]]:
    """Join LONGSTRN ``&``+CONTINUE chains in native card triples.

    ``cpp.read_header`` surfaces parsed ``(key, value, comment)`` triples
    where a CONTINUE card's raw quoted field rides in its comment slot and
    the ``&`` chain markers survive in the values. Header text goes through
    ``fast_parse_header_cards`` instead, which joins the chains itself; this
    mirrors it: a string value ending in ``&`` is chain notation and joins the
    CONTINUE card(s) that follow, while the ``&`` is restored verbatim when
    no CONTINUE card continues it. Bare CONTINUE cards append to the
    preceding string-typed card; a CONTINUE card after anything else is
    malformed and stays visible as its own card.

    Accepts ``Card`` records or plain tuples; returns a rebuilt
    ``list[Card]``, or the input unchanged when no CONTINUE card is present
    (the overwhelmingly common case).
    """
    from ..header_parser import (
        FastHeaderParser,
        _parse_string_value,
        _split_longstr,
        _split_value_comment,
    )

    seq = list(cards)
    if not any(str(card[0]) == "CONTINUE" for card in seq):
        return cards

    out: list[Card] = []
    target: int | None = None  # index of the last string-typed card
    marker: int | None = None  # index of a card with a pending trailing '&'

    def restore_marker() -> None:
        nonlocal marker
        if marker is not None:
            card = out[marker]
            out[marker] = Card(card.key, card.value + "&", card.comment)
            marker = None

    for card in seq:
        key, value, comment = card
        key = str(key)
        comment = "" if comment is None else str(comment)
        segment_card = key == "CONTINUE"
        if segment_card and comment.startswith("=") and not value:
            # CFITSIO leaves the text of a ``CONTINUE= 'x'`` card in the
            # comment slot, but it is a value card named CONTINUE: its long
            # string reader continues a value only with ``CONTINUE  ``.
            text, note = _split_value_comment(comment[1:])
            value, comment, segment_card = _parse_string_value(text), note or "", False
        if not segment_card:
            # Any non-CONTINUE card ends the chain: the '&' is content again,
            # and only a string-valued card can be the next CONTINUE target
            # (a CONTINUE after a number or COMMENT is an orphan).
            restore_marker()
            out.append(Card(key, value, comment))
            target = None
            if isinstance(value, str) and key not in _COMMENTARY_KEYS:
                if value.endswith("&"):
                    out[-1] = Card(key, value[:-1], comment)
                    marker = len(out) - 1
                    # A trailing '&' IS the quoted-chain signal: only a quoted
                    # LONGSTRN field can carry one, so this card is a chain
                    # target whatever its content looks like. Without this,
                    # _is_string_typed judged the *unquoted* value and a legal
                    # chain such as KEY = '(1.5,2.5)(...)&' or a run of digits
                    # came back False -- leaving `target` on the PREVIOUS
                    # card, so the segments were appended to the wrong keyword
                    # and this one's value was truncated with the '&' lost.
                    target = len(out) - 1
                elif _is_string_typed(key, value):
                    target = len(out) - 1
            continue

        # Cpp shape keeps the raw quoted field in the comment slot and the
        # parsed (empty) value in the value slot; an already-normalized card
        # carries its segment in the value instead.
        from_comment = not (isinstance(value, str) and value.strip())
        field = comment if from_comment else value
        if target is None or not isinstance(out[target].value, str):
            # Orphan CONTINUE (malformed): keep it visible as its own card.
            if from_comment:
                cpos = FastHeaderParser._find_comment_separator(field)
                if cpos != -1:
                    segment = field[:cpos].strip()
                    seg_comment = field[cpos + 1 :].strip()
                else:
                    segment = field.strip()
                    seg_comment = ""
                seg_value = FastHeaderParser._parse_string_value(segment)
                out.append(Card(key, seg_value, seg_comment))
            else:
                out.append(Card(key, value, comment))
            continue
        cpos = FastHeaderParser._find_comment_separator(field)
        segment = (field[:cpos] if cpos != -1 else field).strip()
        if from_comment:
            seg_comment = field[cpos + 1 :].strip() if cpos != -1 else ""
        else:
            seg_comment = comment.strip()
        if not segment:
            # Blank segment: contributes nothing and closes the marker chain.
            marker = None
            continue
        # A segment that continues the chain: its own marker is notation,
        # not content.
        seg_value, has_marker = _split_longstr(segment)
        head = out[target]
        joined = f"{head.comment} {seg_comment}" if head.comment else seg_comment
        out[target] = Card(
            head.key, head.value + seg_value, joined if seg_comment else head.comment
        )
        marker = target if has_marker else None

    restore_marker()
    return out
