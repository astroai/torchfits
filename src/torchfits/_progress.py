"""The progress events long operations pass to their ``progress=`` callback.

Torch-free and import-free, like :mod:`torchfits._errors`. Every operation
that takes ``progress=`` passes a :class:`Progress` (``table.write``) or a
subclass of it that adds what only that operation knows
(:class:`StageProgress` for ``stage``), so a callback annotated
``Callable[[torchfits.Progress], None]`` serves them all. The callback is
called on the calling thread after each unit of work with ``done`` (and
``total`` when known); it may raise -- ``KeyboardInterrupt`` included -- to
cancel, and the operation then leaves no partial output and no temp file
behind.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class Progress:
    """One step of a long operation, as passed to ``progress=``."""

    done: int
    """Units finished so far (rows for a table write, sources for ``stage``)."""
    total: Optional[int]
    """Units in the whole operation, or ``None`` when unknown (a stream)."""
    unit: str
    """What ``done`` and ``total`` count: ``"rows"`` or ``"sources"``."""
    path: str
    """The file being written; for ``stage``, the source's local copy (``""``
    when that source failed)."""


@dataclass(frozen=True)
class StageProgress(Progress):
    """One finished source of ``stage(progress=...)`` (``unit="sources"``)."""

    source: str = ""
    """The source just finished, with any credentials redacted."""
    fetched: bool = False
    """``True`` when this call transferred the source, ``False`` on a cache hit."""
    bytes_done: int = 0
    """Bytes transferred by this call so far."""
    error: Optional[BaseException] = None
    """The source's failure, or ``None`` (then ``path`` is its local copy)."""


ProgressCallback = Callable[[Progress], None]

__all__ = ["Progress", "ProgressCallback", "StageProgress"]
