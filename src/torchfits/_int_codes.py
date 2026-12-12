"""FITS integer storage: what each integer code stores, and the offset
conventions that store int8 and uint16/32/64 values in them.

A convention column (``TZEROn``) or image (``BZERO``) stores ``value - offset``
in the code of the dtype's width; ``B`` is unsigned, so int8 takes -128 (FITS
4.0 sections 5.3 and 7.2.5). An ASCII table's ``Iw`` field is decimal text and
has no convention: it holds the values themselves.
"""

from __future__ import annotations

import functools
from typing import Any

# The integer each binary-table TFORM code stores (image BITPIX 8/16/32/64).
CODE_RANGE: dict[str, tuple[int, int]] = {
    "B": (0, 2**8 - 1),
    "I": (-(2**15), 2**15 - 1),
    "J": (-(2**31), 2**31 - 1),
    "K": (-(2**63), 2**63 - 1),
}
CODE_DTYPE = {"B": "uint8", "I": "int16", "J": "int32", "K": "int64"}
CODE_BITPIX = {"B": 8, "I": 16, "J": 32, "K": 64}
INT64_MIN, INT64_MAX = CODE_RANGE["K"]

# dtype name -> (code, offset) of its offset convention.
OFFSET_CONVENTION: dict[str, tuple[str, int]] = {
    "int8": ("B", -(2**7)),
    "uint16": ("I", 2**15),
    "uint32": ("J", 2**31),
    "uint64": ("K", 2**63),
}
# The same by code: the convention's offset, and the dtype of its values.
CONVENTION_OFFSET = {code: offset for code, offset in OFFSET_CONVENTION.values()}
CONVENTION_DTYPE = {code: name for name, (code, _) in OFFSET_CONVENTION.items()}


@functools.lru_cache(maxsize=256)
def dtype_convention(dtype: Any) -> tuple[str, int] | None:
    """``OFFSET_CONVENTION`` entry of a numpy or torch dtype, else None.

    Cached by dtype: numpy builds ``dtype.name`` in Python on every access,
    and the table writers ask for every column and variable-length cell.
    """
    name = getattr(dtype, "name", None)
    if not isinstance(name, str):  # a torch.dtype
        name = str(dtype).removeprefix("torch.")
    return OFFSET_CONVENTION.get(name)


def shifted_range(code: str, offset: int) -> tuple[int, int]:
    """The values *code* holds stored with *offset*: ``stored + offset``."""
    low, high = CODE_RANGE[code]
    return low + offset, high + offset


def convention_dtype_of(code: str | None, tzero: float) -> str | None:
    """The dtype a column of TFORM *code* with ``TSCAL = 1`` and *tzero*
    decodes to under an offset convention, else None.

    *tzero* must be the offset, within 1e-5 for ``I`` and ``J``: CFITSIO's
    test (``is_unsigned_*_offset`` in ``fits_detail.h``).
    """
    offset = CONVENTION_OFFSET.get(code or "")
    if offset is None:
        return None
    if tzero == offset or (code in ("I", "J") and abs(tzero - offset) < 1e-5):
        return CONVENTION_DTYPE[code or ""]
    return None


def as_integral(value: Any) -> int | None:
    """*value* as an int when it is an integral number (or numeric text);
    None for a bool, a fraction or anything that is not a number."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not number.is_integer():
        return None
    return int(value) if isinstance(value, int) else int(number)


# CFITSIO writes and reads ASCII-table numbers through float64 (``ffi8fstr``,
# ``fffstri8``), which holds every integer up to 2**53 and only some past it.
ASCII_INT_EXACT = 2**53


def ascii_iw_bounds(width: int) -> tuple[int, int]:
    """The integers an ASCII-table ``Iw`` field holds exactly: those whose
    decimal text fits in *width* characters, up to ``ASCII_INT_EXACT``."""
    return (
        max(1 - 10 ** (width - 1), -ASCII_INT_EXACT),
        min(10**width - 1, ASCII_INT_EXACT),
    )


# The dtype an ASCII table writes each integer dtype's values as, and the
# ``Iw`` the writers give it (cpp_src/fits_bindings.cpp ``ascii_tform``).
_ASCII_WIDER = {
    "int8": "int16",
    "uint16": "int32",
    "uint32": "int64",
    "uint64": "int64",
}
_ASCII_IW = {"uint8": "I3", "int16": "I6", "int32": "I11", "int64": "I20"}


def ascii_integer_storage(dtype: str) -> tuple[str, str] | None:
    """``(dtype written, Iw)`` of an integer column of *dtype* in an ASCII
    table; None for any other dtype.

    The field is text, so int8 and the unsigned dtypes are written as their
    values in a signed dtype that holds them, never through a ``TZERO``
    convention (and only up to ``ASCII_INT_EXACT``).
    """
    stored = _ASCII_WIDER.get(dtype, dtype)
    iw = _ASCII_IW.get(stored)
    return None if iw is None else (stored, iw)
