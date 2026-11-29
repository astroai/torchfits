"""The progress event long operations pass to their ``progress=`` callback.

Torch-free and import-free, like :mod:`torchfits._errors`. The convention
(shared with :class:`torchfits.staging.StageProgress`): the callback is called
on the calling thread after each unit of work with ``done`` (and ``total``
when known); it may raise -- ``KeyboardInterrupt`` included -- to cancel, and
the operation then leaves no partial output and no temp file behind.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class Progress:
    """One step of a long operation, as passed to ``progress=``."""

    done: int
    """Units finished so far (rows for a table write)."""
    total: Optional[int]
    """Units in the whole operation, or ``None`` when unknown (a stream)."""
    unit: str
    """What ``done`` and ``total`` count: ``"rows"``."""
    path: str
    """The file being written."""


ProgressCallback = Callable[[Progress], None]

__all__ = ["Progress", "ProgressCallback"]
