"""
Fast Python-side header parser for FITS headers.

This module provides optimized parsing of FITS header strings returned by the
bulk C++ read_header_to_string() function, avoiding Python/C++ round trips.
"""

import re
from typing import Any, Dict, Optional

# Used for mypy: header values can be str, int, float, bool, complex, or None


class FastHeaderParser:
    """
    High-performance FITS header parser.

    Parses the raw header string returned by C++ fits_hdr2str() into a
    Python dictionary, minimizing overhead and providing comprehensive
    FITS keyword handling.
    """

    # FITS value type patterns
    _COMPLEX_PATTERN = re.compile(
        r"^\(\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s*\)$"
    )

    # Keywords whose *typing* is forced to string even when a file writes the
    # value unquoted. Deliberate, not incidental: astropy and read_keys() would
    # type an unquoted `EXTNAME = 12` as the int 12, and torchfits callers use
    # header.get("EXTNAME") as an HDU *name* (see _hdu/hdu_list.py,
    # cli/common.py), so an int there is worse than a string. Also tracks the
    # keyword a bare CONTINUE card extends.
    _STRING_KEYWORDS = {
        "EXTNAME",
        "EXTTYPE",
        "COMMENT",
        "HISTORY",
        "CONTINUE",
        "CTYPE1",
        "CTYPE2",
        "CTYPE3",
        "CTYPE4",
        "CUNIT1",
        "CUNIT2",
        "CUNIT3",
        "CUNIT4",
        "OBJECT",
        "TELESCOP",
        "INSTRUME",
        "OBSERVER",
        "DATE-OBS",
        "DATE",
        "ORIGIN",
    }

    @classmethod
    def parse_header_string(cls, header_string: str) -> Dict[str, Any]:
        """
        Parse a FITS header string into a dictionary.

        The mapping the Header of read_header gives for the same text: a
        repeated keyword keeps its first value, COMMENT and HISTORY their
        latest line. The comment of the card a keyword shows also shows, as
        ``KEY_COMMENT``: the comment read_header's card holds, those of the
        CONTINUE cards of a long string joined on.

        Args:
            header_string: Raw header string from fits_hdr2str()

        Returns:
            Dictionary of header keywords and values

        Raises:
            ValueError: If header string is malformed
        """
        header: Dict[str, Any] = {}
        # The keyword whose string value a CONTINUE card extends: None makes
        # the card an orphan, "" drops it with a repeated keyword's value.
        target: Optional[str] = None
        # A string whose LONGSTRN '&' was dropped for a CONTINUE card that
        # should follow; restored when none does.
        pending: Optional[str] = None
        # Whether a COMMENT or HISTORY value card left a KEY_COMMENT that a
        # later line of the keyword, which has none, has to take away.
        latest_comment = False
        for i in range(0, len(header_string), 80):
            card = header_string[i : i + 80]
            if card.startswith("CONTINUE") and card[8:9] != "=":
                if target:
                    text, marker, comment = _continue_segment(card)
                    header[target] += text
                    pending = target if marker else None
                    if comment:
                        # The keyword's comment, as read_header joins it.
                        note = header.get(f"{target}_COMMENT")
                        header[f"{target}_COMMENT"] = (
                            f"{note} {comment}" if note else comment
                        )
                elif target is None and "CONTINUE" not in header:
                    # An orphan keeps its own card: its segment, first wins.
                    header["CONTINUE"] = cls._parse_card(card)[1]
                    comment = _continue_segment(card)[2]
                    if comment:
                        header["CONTINUE_COMMENT"] = comment
                continue
            # Any other card ends the chain: a pending '&' is text after all.
            if pending is not None:
                header[pending] += "&"
                pending = None
            target = None
            # A value card ('=' in column 9), tested first as most cards
            # are; COMMENT and HISTORY are commentary even so, as CFITSIO
            # reads them. The same test as in fast_parse_header_cards.
            if (
                card[8:9] == "="
                and card[0] != " "
                and not card.startswith(("COMMENT ", "HISTORY ", "END     "))
            ):
                keyword = card[:8].strip()
                value_str, comment = _split_value_comment(card[9:])
                value, marker = _type_value(value_str, keyword)
            elif card.startswith("END     "):
                # Stop before the blank padding after the END card.
                break
            elif not card or card.isspace():
                continue
            elif card[0] == " ":
                # Not a keyword (a keyword starts in column 1): text under
                # the blank keyword, whose first card the mapping shows.
                if "" not in header:
                    header[""] = card[8:].rstrip()
                continue
            elif card.startswith(("COMMENT ", "HISTORY ")):
                # Commentary, even with '=' in column 9 (as CFITSIO reads
                # it): the mapping shows the latest line.
                header[card[:7]] = card[8:].strip()
                if latest_comment:
                    header.pop(f"{card[:7]}_COMMENT", None)
                continue
            elif card.startswith("HIERARCH") and "=" in card:
                # ESO convention: the full long keyword with a typed value.
                keyword, value, marker, comment = _hierarch_value(card[8:])
            else:
                # A text card without a value: a repeat keeps the first.
                keyword = card[:8].strip()
                if keyword and (keyword not in header or keyword in _LATEST_WINS):
                    header[keyword] = card[8:].strip()
                continue
            # A string value is a CONTINUE target unless its name is blank,
            # as for read_header.
            if keyword not in header or keyword in _LATEST_WINS:
                header[keyword] = value
                if comment:
                    header[f"{keyword}_COMMENT"] = comment
                    if keyword in _LATEST_WINS:
                        latest_comment = True
                elif latest_comment and keyword in _LATEST_WINS:
                    header.pop(f"{keyword}_COMMENT", None)
                if keyword and isinstance(value, str):
                    target = keyword
                    if marker:
                        pending = keyword
            elif keyword and isinstance(value, str):
                target = ""
        if pending is not None:
            # Text without an END card: no CONTINUE card followed either.
            header[pending] += "&"
        return header

    @classmethod
    def _parse_card(cls, card: str) -> tuple[Optional[str], Any, Optional[str]]:
        """
        Parse a single 80-character FITS card.

        Returns:
            (keyword, value, comment) tuple
        """
        if len(card) != 80:
            card = card.ljust(80)

        # Skip empty cards
        if card.isspace() or not card:
            return None, None, None
        if card.startswith(" "):
            # A keyword starts in column 1 (FITS 4.0 §4.1.2.1): `` BSCALE =``
            # is commentary with a blank name, as CFITSIO reads it.
            return "", card[8:].rstrip(), None

        if card.startswith(("COMMENT ", "HISTORY ")):
            # Commentary, even with '=' in column 9 (as CFITSIO reads it).
            return card[:7], card[8:].strip(), None

        # Look for equals sign at position 8
        if card[8] == "=":
            # ``CONTINUE= 'x'`` too: a value card named CONTINUE, not a long
            # string segment, as CFITSIO reads it.
            keyword = card[:8].strip()
            value_str, comment = _split_value_comment(card[9:])
            value, marker = _type_value(value_str, keyword)
            # A lone card keeps its LONGSTRN '&': no CONTINUE card is in view.
            return keyword, value + "&" if marker else value, comment

        keyword = card[:8].strip()
        if keyword == "CONTINUE":
            # A long string segment, alone: it keeps its '&'.
            text, marker, comment = _continue_segment(card)
            return keyword, text + "&" if marker else text, comment
        if keyword == "HIERARCH" and "=" in card:
            # ESO convention: ``HIERARCH ESO TEL AMBI TEMP = 12.5 / c``
            # exposes the full dotted name as the keyword with a typed
            # value, instead of a raw "HIERARCH" -> text mapping.
            key, value, marker, comment = _hierarch_value(card[8:])
            return key, value + "&" if marker else value, comment
        if keyword:
            return keyword, card[8:].strip(), None
        return None, None, None

    @classmethod
    def _find_comment_separator(cls, value_comment: str) -> int:
        """
        Find the position of the comment separator ('/').

        Handles quoted strings properly to avoid false positives.
        """
        idx = value_comment.find("/")
        if idx == -1:
            return -1

        quote_idx = value_comment.find("'")
        if quote_idx == -1 or quote_idx > idx:
            return idx

        # Fast path: check if the first slash comes after the LAST quote in the string
        r_quote_idx = value_comment.rfind("'")
        if idx > r_quote_idx:
            return idx

        in_quotes = False
        i = 0
        n = len(value_comment)
        while i < n:
            char = value_comment[i]
            if char == "'":
                if in_quotes and i + 1 < n and value_comment[i + 1] == "'":
                    # Escaped quote inside string
                    i += 2
                    continue
                else:
                    # Toggle quote state
                    in_quotes = not in_quotes
            elif char == "/" and not in_quotes:
                return i
            i += 1
        return -1

    @classmethod
    def _parse_string_value(cls, quoted_str: str) -> str:
        """
        Parse a quoted FITS string value.

        Handles escaped quotes and proper string termination.
        """
        if not quoted_str.startswith("'"):
            return quoted_str

        # Check if there are internal quotes. If not, simple slice is fastest.
        # The string ends with the first unmatched quote.
        # For a string without escaped quotes (''), it's just stripping first/last quote.
        end_idx = quoted_str.find("'", 1)
        if end_idx == -1:
            return quoted_str[1:]

        if "''" not in quoted_str:
            return quoted_str[1:end_idx].rstrip()

        # We search for the first unescaped quote AFTER the opening quote.
        # We use [1:] to protect the opening quote at index 0 from being replaced.
        end_idx = quoted_str[1:].replace("''", "  ").find("'")
        if end_idx == -1:
            return quoted_str[1:].replace("''", "'").rstrip()
        # Add 1 back to end_idx because we searched in quoted_str[1:]
        return quoted_str[1 : end_idx + 1].replace("''", "'").rstrip()


def _parse_fits_number(text: str) -> "float | int | None":
    """Parse a FITS numeric literal; return None when it is not one.

    Accepts Fortran-style D exponents (``1D5``), which legacy headers use and
    Python's float() rejects. Rejects Python-only spellings that are not FITS
    numbers (underscore separators such as ``1_0``, ``inf``, ``nan``): only
    the characters the C++ ``parse_fits_number`` accepts may appear.
    """
    cleaned = text.strip()
    if not cleaned or cleaned.strip("0123456789+-.EeDd"):
        return None
    try:
        if "." in cleaned or "e" in cleaned or "E" in cleaned:
            return float(cleaned.replace("D", "E").replace("d", "e"))
        return int(cleaned)
    except ValueError:
        try:
            return float(cleaned.replace("D", "E").replace("d", "e"))
        except ValueError:
            return None


_find_comment_separator = FastHeaderParser._find_comment_separator
# Keywords the mapping shows the latest card of, as Header does; any other
# keyword shows its first. Also for a card named so that is not commentary.
_LATEST_WINS = ("COMMENT", "HISTORY")
_parse_string_value = FastHeaderParser._parse_string_value
_STRING_KEYWORDS = FastHeaderParser._STRING_KEYWORDS
_COMPLEX_PATTERN = FastHeaderParser._COMPLEX_PATTERN


def _split_value_comment(field: str) -> tuple[str, Optional[str]]:
    """Split the text after a card's ``=`` into its value text and comment.

    The comment is None when the card has no ``/`` outside a quoted string.
    """
    idx = field.find("/")
    if idx == -1:
        return field.strip(), None
    if field.find("'", 0, idx) == -1:
        # No quote before the first '/': the common case, without the scan.
        return field[:idx].strip(), field[idx + 1 :].strip()
    field = field.strip()
    cpos = _find_comment_separator(field)
    if cpos == -1:
        return field, None
    return field[:cpos].strip(), field[cpos + 1 :].strip()


def _type_value(value_str: str, keyword: str) -> tuple[Any, bool]:
    """Type a card's value text (comment and blanks removed).

    Returns ``(value, marker)``: ``marker`` is whether a quoted string ended
    in the LONGSTRN ``&``, which ``value`` then lacks (see _split_longstr).
    An empty value is None; an unquoted value of a string-typed keyword, or
    one that is no FITS number, logical or complex pair, stays text.
    """
    if not value_str:
        return None, False
    first = value_str[0]
    if first == "'":
        # _split_longstr, inline: most values are quoted strings or numbers.
        value = _parse_string_value(value_str)
        if value.endswith("&"):
            return value[:-1], True
        return value, False
    if keyword in _STRING_KEYWORDS:
        return value_str, False
    if first in "+-0123456789.":
        number = _parse_fits_number(value_str)
        if number is not None:
            return number, False
    elif value_str == "T":
        return True, False
    elif value_str == "F":
        return False, False
    elif first == "(":
        pair = _COMPLEX_PATTERN.match(value_str)
        if pair:
            return complex(_complex_part(pair[1]), _complex_part(pair[2])), False
    return value_str, False


def _hierarch_value(rest: str) -> tuple[str, Any, bool, Optional[str]]:
    """Type a HIERARCH value card from its text after ``HIERARCH``.

    ``rest`` holds a ``=``. Returns ``(long keyword, value, marker,
    comment)``, typed as _type_value does for the keyword HIERARCH, not for
    the long key's first 8 characters: ``TELESCOP X = 1.5`` is a number, not
    the string-typed TELESCOP. A value in double quotes, as some HIERARCH
    writers put strings, is the text inside them.
    """
    eq = rest.find("=")
    value_str, comment = _split_value_comment(rest[eq + 1 :])
    if value_str[:1] == '"':
        value, marker = value_str.strip('"'), False
    else:
        value, marker = _type_value(value_str, "HIERARCH")
    return rest[:eq].strip() or "HIERARCH", value, marker, comment


def _split_longstr(field: str) -> tuple[str, bool]:
    """Split a value field into ``(value, marker)``.

    ``marker`` is whether the field is a quoted string whose last non-blank
    is ``&``: the LONGSTRN continuation marker (FITS 4.0 §4.2.1.2), dropped
    from ``value``. Blanks may sit between it and the closing quote,
    ``'extending& '``. An unquoted field is returned as is, with no marker.
    """
    if not field.startswith("'"):
        return field, False
    value = _parse_string_value(field)
    if value.endswith("&"):
        return value[:-1], True
    return value, False


def _continue_segment(card: str) -> tuple[str, bool, Optional[str]]:
    """``(text, marker, comment)`` of a CONTINUE card's long string segment.

    ``marker`` is whether the segment ends in the LONGSTRN ``&``, which
    ``text`` then lacks (see _split_longstr). Per the FITS standard the
    trailing blanks of a segment are dropped before concatenation; a blank
    segment carries no marker, so it closes the chain.
    """
    segment, comment = _split_value_comment(card[8:])
    text, marker = _split_longstr(segment)
    return text, marker, comment


def _complex_part(text: str) -> float:
    """One part of a complex pair, a FITS number (``-2.5D-1`` included)."""
    number = _parse_fits_number(text)
    if number is None:
        raise ValueError(f"not a FITS number: {text!r}")
    return float(number)


# Each byte >= 0x80 read as a blank, as read_header_string blanks it.
_HIGH_BYTES_BLANKED = bytes(range(128)) + b" " * 128


def header_text_from_bytes(raw: bytes) -> str:
    """The text read_header parses, from the raw bytes of a header.

    As read_header_string gives it: each card up to a NUL byte and blanks
    after it (fits_hdr2str copies the cards as C strings), each byte >= 0x80
    a blank.
    """
    raw = raw.translate(_HIGH_BYTES_BLANKED)
    if b"\0" in raw:
        raw = b"".join(
            raw[i : i + 80].split(b"\0", 1)[0].ljust(80) for i in range(0, len(raw), 80)
        )
    return raw.decode("ascii")


def fast_parse_header(header_string: str) -> Dict[str, Any]:
    """
    Convenience function for fast header parsing.

    Args:
        header_string: Raw header string from C++ fits_hdr2str()

    Returns:
        Dictionary of header keywords and values
    """
    return FastHeaderParser.parse_header_string(header_string)


def fast_parse_header_cards(
    header_string: str,
) -> list[tuple[str, Any, str]]:
    """Parse a FITS header string into a list of (keyword, value, comment) tuples.

    Args:
        header_string: Raw header string from C++ fits_hdr2str()

    Returns:
        List of ``(keyword, value, comment)`` tuples. ``comment`` is ``""``
        when no comment separator was found on the card.
    """
    cards: list[tuple[str, Any, str]] = []
    append = cards.append
    # Index of the card whose string value a CONTINUE card extends; -1 makes
    # the card an orphan. Only the card right before can be the target: a
    # number, COMMENT or blank card in between makes it an orphan.
    target = -1
    # Index of a card whose LONGSTRN '&' was dropped for a CONTINUE card that
    # should follow; restored when none does.
    pending = -1
    for i in range(0, len(header_string), 80):
        card = header_string[i : i + 80]
        if card.startswith("CONTINUE") and card[8:9] != "=":
            text, marker, comment = _continue_segment(card)
            if target == -1:
                # Orphan CONTINUE card (malformed): keep it visible as is.
                append(("CONTINUE", text + "&" if marker else text, comment or ""))
                continue
            key, value, note = cards[target]
            # A comment on a CONTINUE card belongs to the keyword (writers
            # put a long value's comment on the last segment).
            if comment:
                note = f"{note} {comment}" if note else comment
            cards[target] = (key, value + text, note)
            pending = target if marker else -1
            continue
        # Any other card ends the chain: a pending '&' is text after all.
        if pending != -1:
            key, value, note = cards[pending]
            cards[pending] = (key, value + "&", note)
            pending = -1
        target = -1
        # A value card ('=' in column 9), tested first as most cards are;
        # COMMENT and HISTORY are commentary even so, as CFITSIO reads them.
        if (
            card[8:9] == "="
            and card[0] != " "
            and not card.startswith(("COMMENT ", "HISTORY ", "END     "))
        ):
            keyword = card[:8].strip()
            value_str, comment = _split_value_comment(card[9:])
            value, marker = _type_value(value_str, keyword)
        elif card.startswith("END     "):
            break
        elif not card or card.isspace():
            continue
        elif card[0] == " ":
            # A keyword starts in column 1 (FITS 4.0 §4.1.2.1): `` BSCALE =``
            # is commentary with a blank name, as CFITSIO reads it.
            append(("", card[8:].rstrip(), ""))
            continue
        elif card.startswith(("HISTORY ", "COMMENT ")):
            # Commentary, even with '=' in column 9 (as CFITSIO reads it).
            append((card[:7], card[8:].strip(), ""))
            continue
        elif card.startswith("HIERARCH") and "=" in card:
            keyword, value, marker, comment = _hierarch_value(card[8:])
        else:
            # A text card without a value; a blank name is no card at all.
            keyword = card[:8].strip()
            if keyword:
                append((keyword, card[8:].strip(), ""))
            continue
        append((keyword, value, comment or ""))
        # A blank name is no CONTINUE target.
        if keyword and isinstance(value, str):
            target = len(cards) - 1
            if marker:
                pending = target
    if pending != -1:
        # Text without an END card: no CONTINUE card followed either.
        key, value, note = cards[pending]
        cards[pending] = (key, value + "&", note)
    return cards
