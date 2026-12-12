"""Table columns stored with an offset the caller chose.

uint16/uint32/uint64 and int8 columns are stored through the FITS offset
conventions (``TZERO`` = 32768, 2**31, 2**63, -128). A caller who gives
another ``TZERO`` (``schema={"c": {"bzero": 0}}`` or a ``TZEROn`` header card)
means it: the stored integers are ``value - TZERO`` and the card says so.
Shifting by the convention offset and then writing the caller's card made
uint16 ``[0, 1, 32768, 65535]`` with ``TZERO = 0`` read back as
``[-32768, -32767, 0, 32767]``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .._int_codes import (
    CODE_DTYPE,
    CODE_RANGE,
    OFFSET_CONVENTION,
    as_integral,
    dtype_convention,
)
from .._native_arrays import is_tensor
from ..fits_schema import parse_tform


def caller_zero(meta: Dict[str, Any], header: Any, index: int) -> Optional[int]:
    """The integral ``TZERO`` the caller set for column ``index`` (1-based).

    The schema's ``bzero`` wins over a ``TZEROn`` header card, as it does when
    the native writer stamps the column. A fractional offset is a scaled
    column, not an integer storage offset: ``None``.
    """
    value = meta.get("bzero")
    if value is None and header is not None:
        getter = getattr(header, "get", None)
        value = getter(f"TZERO{index}") if getter is not None else None
    return as_integral(value)


def offset_storage(
    name: str, value: Any, zero: int, code: Optional[str]
) -> Tuple[Any, str]:
    """``value - zero`` as the stored integers of TFORM ``code``.

    ``code`` is the caller's TFORM letter, or ``None`` to choose the
    narrowest signed storage that holds every value of the column's dtype
    (uint16 with ``TZERO = 0`` is ``J``), or failing that every value
    present. A value that does not fit raises before anything is written.
    """
    import numpy as np

    arr = value.detach().cpu().numpy() if is_tensor(value) else np.asarray(value)
    info = np.iinfo(arr.dtype)
    dtype_lo, dtype_hi = int(info.min), int(info.max)
    if arr.size:
        data_lo, data_hi = int(arr.min()), int(arr.max())
    else:
        data_lo, data_hi = 0, 0
    if code is None:
        # The narrowest signed code ('B' is unsigned).
        for candidate in ("I", "J", "K"):
            low, high = CODE_RANGE[candidate]
            if low <= dtype_lo - zero and dtype_hi - zero <= high:
                code = candidate
                break
        else:
            code = "K"
    if code not in CODE_RANGE:
        raise ValueError(
            f"column {name!r}: TZERO = {zero} needs an integer TFORM "
            f"(B, I, J or K), not {code!r}"
        )
    low, high = CODE_RANGE[code]
    if not (low <= data_lo - zero and data_hi - zero <= high):
        raise ValueError(
            f"column {name!r}: values [{data_lo}, {data_hi}] minus TZERO = "
            f"{zero} do not fit TFORM {code} [{low}, {high}]"
        )
    # Modulo 2**64 and reinterpreted as int64: exact, since every result was
    # just checked to fit (no float64 round trip for uint64 values).
    shifted = arr.astype(np.uint64) - np.uint64(zero % 2**64)
    stored = shifted.view(np.int64).astype(CODE_DTYPE[code])
    return np.ascontiguousarray(stored), code


def int8_cells(value: Any) -> Optional[List[Any]]:
    """The cells of an int8 variable-length column (a list of int8 arrays or
    tensors) as numpy arrays; None for any other value."""
    import numpy as np

    if not isinstance(value, (list, tuple)) or not value:
        return None
    int8 = OFFSET_CONVENTION["int8"]
    cells = []
    for cell in value:
        if not (is_tensor(cell) or isinstance(cell, np.ndarray)):
            return None
        if dtype_convention(cell.dtype) != int8:
            return None
        cells.append(cell.detach().cpu().numpy() if is_tensor(cell) else cell)
    return cells


def caller_offset_storage(
    name: str, value: Any, tform: Any, zero: int
) -> Optional[Tuple[Any, str]]:
    """``offset_storage`` of an int8 / uint16 / uint32 / uint64 array or
    tensor, or of each int8 variable-length cell (a list back), whose
    convention offset is not the caller's *zero*, in the code of the caller's
    TFORM (*tform*, or None); None for any other column."""
    import numpy as np

    cells = int8_cells(value)
    convention: Optional[Tuple[str, int]]
    if cells is not None:
        convention = OFFSET_CONVENTION["int8"]
    elif is_tensor(value) or isinstance(value, np.ndarray):
        convention = dtype_convention(value.dtype)
    else:
        return None
    if convention is None or convention[1] == zero:
        return None
    code = parse_tform(tform).code if tform is not None else None
    if cells is None:
        return offset_storage(name, value, zero, code)
    # Every cell gets the same code: it is chosen from the dtype's range.
    stored = [offset_storage(name, cell, zero, code) for cell in cells]
    return [cell for cell, _ in stored], stored[0][1]
