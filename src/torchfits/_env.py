"""Lightweight environment settings shared by local and remote I/O."""

import os


def durable() -> bool:
    """Whether writes and cache promotions should be synced to disk."""
    return os.environ.get("TORCHFITS_FSYNC", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
