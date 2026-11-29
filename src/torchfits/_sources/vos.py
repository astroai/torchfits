"""VOSpace source through the optional ``vos`` client (internal).

``vos.Client.copy`` checks the transfer against the node's MD5 itself, so a
download here is one copy into the temporary file (no byte-level resume: the
client restarts a broken transfer).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from torchfits.vos_uri import normalize_vos_uri

from .base import CancelCheck, FetchResult, Progress, Source, SourceVersion


def _vos_module() -> Any:
    try:
        return importlib.import_module("vos")
    except ImportError as exc:
        raise ImportError(
            "vos/vault paths require the optional 'vos' package (pip/pixi install vos)"
        ) from exc


class VosSource(Source):
    """``vos:`` / ``vos://`` / ``vault:`` URI."""

    def __init__(self, uri: str) -> None:
        super().__init__(uri)
        self.full_uri = normalize_vos_uri(uri)

    @property
    def cache_key(self) -> str:
        # Short and long forms share one cache entry.
        return self.full_uri

    def _client(self) -> Any:
        return _vos_module().Client()

    def stat(self) -> SourceVersion:
        node = self._client().get_node(self.full_uri, force=True)
        props = getattr(node, "props", {}) or {}
        length = props.get("length")
        try:
            size = int(length) if length is not None else None
        except (TypeError, ValueError):
            size = None
        tag = props.get("MD5") or props.get("date")
        return SourceVersion(size, str(tag) if tag else None)

    def read_range(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        handle = self._client().open(
            self.full_uri,
            view="data",
            byte_range=f"bytes={offset}-{offset + length - 1}",
        )
        try:
            return bytes(handle.read(length))
        finally:
            handle.close()

    def download(
        self,
        tmp: Path,
        *,
        check: CancelCheck | None = None,
        progress: Progress | None = None,
    ) -> FetchResult:
        vos = _vos_module()
        if tmp.exists():
            tmp.unlink()
        client = vos.Client()
        client.copy(self.full_uri, str(tmp))
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise OSError(f"{self.display}: vos copy produced empty file")
        size = tmp.stat().st_size
        if progress is not None:
            progress(size)
        return FetchResult(framed=True, version=SourceVersion(size, None))
