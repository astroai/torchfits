"""Torch-free pixel plumbing: numpy results and tensor/array duck typing.

Reading a FITS image and writing it somewhere else (``torchfits compress``,
``cutout``, ``diff``, a ``write`` of an HDU list opened from a file) only moves
bytes. Those paths take the decoded pixels as numpy arrays and never import
PyTorch, whose import costs about a second. Nothing here imports torch: a value
can only be a ``torch.Tensor`` once something else has imported torch, so the
checks below look in ``sys.modules`` instead.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
from collections.abc import Iterator
from typing import Any


@contextlib.contextmanager
def numpy_export() -> Iterator[None]:
    """Native reads on this thread return numpy arrays instead of tensors.

    Same decoded buffer, same dtype and shape, no copy: only the Python
    wrapper differs. Scoped to the calling thread and restored on exit.
    """
    import torchfits._C as cpp

    previous = cpp.set_numpy_export(True)
    try:
        yield
    finally:
        cpp.set_numpy_export(previous)


def is_tensor(value: Any) -> bool:
    """``isinstance(value, torch.Tensor)`` without importing torch."""
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(value, torch.Tensor)


def plain_tensor(tensor: Any) -> Any:
    """*tensor* without its autograd graph, and with its values in memory.

    PyTorch keeps the sign of some tensors in a flag (``x.conj()``,
    ``x.conj().imag``): their memory holds the numbers with the other sign, and
    whoever reads it, as every writer does, would store those.
    """
    return tensor.detach().resolve_conj().resolve_neg()


def plain_cells(values: Any) -> Any:
    """*values*, with :func:`plain_tensor` of its tensors if it is a list with one
    that keeps its sign in a flag: NumPy refuses to read those."""
    if type(values) in (list, tuple) and any(
        is_tensor(cell) and (cell.is_neg() or cell.is_conj()) for cell in values
    ):
        return [plain_tensor(cell) if is_tensor(cell) else cell for cell in values]
    return values


def dtype_name(value: Any) -> str:
    """Element type of a tensor or numpy array: ``"int16"``, ``"float32"``...

    Torch and numpy spell the shared dtypes the same way (``bool``,
    ``uint16``, ``complex64``, ...), so one table serves both.
    """
    dtype = value.dtype
    name = getattr(dtype, "name", None)  # numpy: native name, any byte order
    if isinstance(name, str):
        return name
    return str(dtype).removeprefix("torch.")


def is_floating(value: Any) -> bool:
    """Floating-point (not complex) pixels, for a tensor or numpy array."""
    if is_tensor(value):
        return bool(value.is_floating_point())
    return bool(value.dtype.kind == "f")


def numel(value: Any) -> int:
    """Element count of a tensor or numpy array."""
    if is_tensor(value):
        return int(value.numel())
    return int(value.size)


class LazyModule:
    """Module stand-in that imports on first attribute access.

    Unlike ``importlib.util.LazyLoader`` it registers nothing in
    ``sys.modules``, so ``"torch" in sys.modules`` stays an honest answer to
    "has torch been imported?".
    """

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str) -> Any:
        return getattr(importlib.import_module(self._name), attr)
