"""BLANK of an image written from int8 or unsigned pixels.

FITS ``BLANK`` is a stored code: the reader compares it with the integer in
the file, before ``BSCALE``/``BZERO``. int8 and uint16/32/64 images are stored
offset by ``BZERO`` (-128, 2**15, 2**31, 2**63), so a caller's ``BLANK`` given
in the pixels' own values names a different stored code. Written unchanged,
int8 ``[-1, 7]`` with ``BLANK = -1`` never matched (the stored byte of -1 is
127), and uint16 ``BLANK = 0`` matched the stored 0, which is pixel 32768.
"""

from __future__ import annotations

from typing import Any

from .._int_codes import OFFSET_CONVENTION, as_integral, shifted_range
from .._native_arrays import dtype_name
from .._hdu.card import Card, written_keys, written_values
from ..hdu import Header


def blank_as_stored_code(header: Any, data: Any) -> Any:
    """*header* with a value-domain ``BLANK`` moved to the stored code.

    A header that already carries the dtype's own ``BZERO`` describes stored
    codes (one copied from a file of this storage, or one this function
    returned), so its ``BLANK`` is one and stays. A ``BLANK`` outside the dtype's values raises ``ValueError``.
    """
    if not header:
        return header
    convention = OFFSET_CONVENTION.get(dtype_name(data))
    if convention is None or not hasattr(header, "items"):
        return header
    code, offset = convention
    # Under the names the writers give the cards: a lowercase "blank" was
    # written as BLANK but left a value, not the stored code.
    values = written_values(header, frozenset({"BLANK", "BZERO"}))
    blank = as_integral(values.get("BLANK"))
    if blank is None or as_integral(values.get("BZERO")) == offset:
        return header
    low, high = shifted_range(code, offset)
    if not low <= blank <= high:
        raise ValueError(
            f"BLANK = {blank} is outside the {dtype_name(data)} pixel values "
            f"[{low}, {high}]"
        )
    out = Header(header)
    for key in written_keys(out, frozenset({"BLANK"})):
        # A plain value would reset the card's comment.
        comments = out.comments(key)
        out[key] = (blank - offset, comments[0] if comments else "")
    # The header now describes stored codes: a later pass over it (the
    # compressed writers build the HDU, then its payload) must not move
    # BLANK again. The marker is the BZERO the header is written with: set
    # on "BZERO", it was outvoted by a later "bzero", and the next pass
    # moved BLANK again.
    spelled = frozenset(written_keys(out, frozenset({"BZERO"})))
    if spelled <= {"BZERO"}:
        out["BZERO"] = offset
        return out
    # In the place of the first card written as BZERO, whatever its
    # spelling, as the writers place it: removing a "bzero" card and setting
    # BZERO put the card after BLANK.
    cards = []
    placed = False
    for card in out.cards:
        if card.key not in spelled:
            cards.append(card)
        elif not placed:
            cards.append(Card("BZERO", offset, ""))
            placed = True
    return Header(cards)
