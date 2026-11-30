"""The progress event long operations pass to their ``progress=`` callback.

Torch-free and import-free, like :mod:`torchfits._errors`. Every operation
that takes ``progress=`` (``table.write``, ``stage``) passes the same
:class:`Progress` type; :class:`torchfits.staging.StageProgress` is an alias
of it. The callback is called on the calling thread after each unit of work
with ``done`` (and ``total`` when known); it may raise -- ``KeyboardInterrupt``
included -- to cancel, and the operation then leaves no partial output and no
temp file behind.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class Progress:
    """One step of a long operation, as passed to ``progress=``.

    ``done``, ``total``, ``unit`` and ``path`` are set by every operation.
    ``source``, ``fetched``, ``bytes_done`` and ``error`` describe one staged
    source (``stage(progress=...)``) and keep their defaults elsewhere.
    """

    done: int
    """Units finished so far (rows for a table write, sources for ``stage``)."""
    total: Optional[int]
    """Units in the whole operation, or ``None`` when unknown (a stream)."""
    unit: str
    """What ``done`` and ``total`` count: ``"rows"`` or ``"sources"``."""
    path: Optional[str]
    """The file being written, or the staged local path (``None`` when that
    source failed)."""
    source: Optional[str] = None
    """``stage``: the source just finished, with any credentials redacted."""
    fetched: bool = False
    """``stage``: ``True`` when this call transferred the source, ``False`` on
    a cache hit."""
    bytes_done: int = 0
    """``stage``: bytes transferred by this call so far."""
    error: Optional[BaseException] = None
    """``stage``: the source's failure, or ``None``."""


ProgressCallback = Callable[[Progress], None]

__all__ = ["Progress", "ProgressCallback"]
