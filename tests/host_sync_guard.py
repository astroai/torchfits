"""Host-synchronisation detector for device-resident code, usable on CPU.

On CUDA/MPS, reading a tensor's value back to Python (``.item()``,
``bool(t)``, ``.tolist()``, ``torch.equal``), copying it to the host
(``.cpu()``, ``.numpy()``) or asking for a data-dependent shape
(``nonzero``, ``masked_select``, boolean-mask indexing) blocks until the
device queue drains. On CPU those calls cost nothing, so a test on a CPU-only
machine never notices one slipping into a hot path.

:func:`no_host_sync` makes them loud on CPU: inside the ``with`` block every
such call raises :class:`HostSyncError`, and torchfits' transforms take
their accelerator code path (the CPU-only early exits are switched off), so
a CPU test proves the CUDA/MPS path is sync-free.

Python control flow on tensor values goes through ``Tensor.__bool__`` and is
caught too; integer conversion of a tensor (``int(t)``) through
``__int__``/``__index__``.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator

import torch

from torchfits.transforms import helpers as _helpers


class HostSyncError(AssertionError):
    """A device -> host synchronisation happened inside :func:`no_host_sync`."""


def _is_bool_index(index: Any) -> bool:
    items = index if isinstance(index, tuple) else (index,)
    return any(torch.is_tensor(i) and i.dtype == torch.bool for i in items)


@contextlib.contextmanager
def no_host_sync() -> Iterator[None]:
    """Raise :class:`HostSyncError` on any host read-back inside the block."""
    Tensor = torch.Tensor
    patched: list[tuple[Any, str, Any]] = []

    def forbid(owner: Any, name: str) -> None:
        original = getattr(owner, name)

        def raiser(*args: Any, **kwargs: Any) -> Any:
            raise HostSyncError(f"host synchronisation: {name}()")

        patched.append((owner, name, original))
        setattr(owner, name, raiser)

    for name in (
        "item",
        "tolist",
        "numpy",
        "cpu",
        "__bool__",
        "__int__",
        "__float__",
        "__index__",
        "nonzero",
        "masked_select",
    ):
        forbid(Tensor, name)
    for name in ("equal", "nonzero", "masked_select", "is_nonzero"):
        forbid(torch, name)

    original_getitem = Tensor.__getitem__

    def getitem(self: torch.Tensor, index: Any) -> Any:
        if _is_bool_index(index):
            raise HostSyncError("host synchronisation: boolean-mask indexing")
        return original_getitem(self, index)

    patched.append((Tensor, "__getitem__", original_getitem))
    Tensor.__getitem__ = getitem  # type: ignore[method-assign]

    allow = _helpers._ALLOW_HOST_SYNC
    _helpers._ALLOW_HOST_SYNC = False
    try:
        yield
    finally:
        _helpers._ALLOW_HOST_SYNC = allow
        for owner, name, original in reversed(patched):
            setattr(owner, name, original)
