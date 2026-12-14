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


def _upper_keys(header: Any) -> str:
    """The keys of *header*, upper-cased, one per line."""
    try:
        return "\n".join(header).upper()
    except TypeError:
        return "\n".join(map(str, header)).upper()


def _keyed_by_spelling(
    header: Any, names: frozenset[str]
) -> tuple[list[str], set[str]]:
    """The names of *names* that are keys of *header* as spelled and found
    nowhere else in its keys, and the names some other key may write.

    A key spelled otherwise (``"bzero"``, ``"HIERARCH BZERO"``) holds the
    name once upper-cased, so a name found once in the keys, and that as a
    key of its own, is that key alone: the usual header needs no scan.
    """
    keys = _upper_keys(header)
    exact: list[str] = []
    other: set[str] = set()
    for name in sorted(names):
        found = keys.count(name)
        if found == 1 and name in header:
            exact.append(name)
        elif found:
            other.add(name)
    return exact, other


def written_keys(header: Any, names: frozenset[str]) -> list[str]:
    """The keys of *header*, as spelled and in no particular order, that the
    writers write as one of the keywords *names* (:func:`written_key_name`).
    *header* is a Header or a dict."""
    exact, other = _keyed_by_spelling(header, names)
    if not other:
        return exact
    return [key for key in header if key in exact or written_key_name(key) in other]


def written_values(header: Any, names: frozenset[str]) -> dict[str, Any]:
    """The values the writers leave in the file for the keywords *names*.

    Keys compare as :func:`written_key_name`. The replay writes the first
    card of each key spelling, in card order, and updates its keyword in
    place, so of two spellings of one keyword (``"BSCALE  "`` then
    ``"BSCALE"``) the later one wins. *header* is a Header or a dict.
    """
    exact, other = _keyed_by_spelling(header, names)
    out = {name: header[name] for name in exact}
    if not other:
        return out
    cards = getattr(header, "cards", None)
    entries = cards if cards is not None else header.items()
    seen: set[str] = set()
    for entry in entries:
        key = entry[0]
        name = written_key_name(key)
        if name not in other or key in _COMMENTARY_KEYS:
            continue
        spelled = str(key).upper()
        if spelled in seen:
            continue
        seen.add(spelled)
        out[name] = entry[1]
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
