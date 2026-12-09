#!/usr/bin/env python3
"""Choose the git ref for the stable documentation channel.

Stable pages follow the newest final release (``vX.Y.Z``, no ``a`` / ``b`` /
``rc``) reachable from HEAD. ``docs.yml`` starts on the push to ``main``, and
the release tag is created after that push, so the release commit is often
built before ``vX.Y.Z`` exists. When this checkout is itself that release —
the project version is a final ``X.Y.Z``, ``docs/changelog.md`` has
``## [X.Y.Z]``, and ``## Unreleased`` is empty — stable docs are built from
HEAD. Later commits keep the tag, so in-flight notes stay on ``/edge/``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_VERSION_LINE = re.compile(r'^version = "([^"]+)"$', re.MULTILINE)
_FINAL_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)\Z")
_FINAL_TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)\Z")


def read_project_version(pyproject: str) -> str | None:
    """Return the first ``version = "..."`` line in a pyproject file."""
    match = _VERSION_LINE.search(pyproject)
    if match is None:
        return None
    return match.group(1)


def unreleased_body(changelog: str) -> str | None:
    """Return the ``## Unreleased`` body, or None when the heading is absent.

    The body is stripped. A release stamp leaves the section empty.
    """
    lines = changelog.splitlines()
    start = None
    for i, line in enumerate(lines):
        if re.fullmatch(r"## Unreleased\s*", line):
            start = i + 1
            break
    if start is None:
        return None
    end = len(lines)
    for j in range(start, len(lines)):
        if lines[j].startswith("## "):
            end = j
            break
    return "\n".join(lines[start:end]).strip()


def _has_release_section(changelog: str, version: str) -> bool:
    return (
        re.search(
            rf"^## \[{re.escape(version)}\](?:\s|$)",
            changelog,
            flags=re.MULTILINE,
        )
        is not None
    )


def _version_key(match: re.Match[str]) -> tuple[int, int, int]:
    major, minor, patch = match.groups()
    return (int(major), int(minor), int(patch))


def choose_stable_ref(
    *,
    head_version: str | None,
    changelog: str,
    merged_tags: Sequence[str],
) -> str:
    """Return ``HEAD`` or a ``vX.Y.Z`` tag to check out for stable docs."""
    finals: list[tuple[tuple[int, int, int], str]] = []
    for tag in merged_tags:
        match = _FINAL_TAG.fullmatch(tag)
        if match is not None:
            finals.append((_version_key(match), tag))
    newest = max(finals)[1] if finals else None

    version_match = _FINAL_VERSION.fullmatch(head_version or "")
    if version_match is not None:
        head_key = _version_key(version_match)
        tag_key = max(finals)[0] if finals else None
        # A newer final version with its notes already stamped and nothing
        # left under Unreleased is the release commit. Its tag may not exist
        # yet; publishing HEAD is what puts those notes on the stable site.
        if (
            unreleased_body(changelog) == ""
            and _has_release_section(changelog, head_version or "")
            and (tag_key is None or head_key > tag_key)
        ):
            return "HEAD"
    if newest is not None:
        return newest
    return "HEAD"


def list_merged_tags(cwd: Path) -> list[str]:
    """Final-or-not ``v*`` tags whose commits are reachable from HEAD."""
    result = subprocess.run(
        ["git", "tag", "--list", "v*", "--merged", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    return result.stdout.split()


def stable_ref(cwd: Path) -> str:
    """Resolve the stable-docs ref for a checkout at *cwd*."""
    pyproject = cwd / "pyproject.toml"
    changelog_path = cwd / "docs" / "changelog.md"
    version = None
    if pyproject.is_file():
        version = read_project_version(pyproject.read_text(encoding="utf-8"))
    changelog = (
        changelog_path.read_text(encoding="utf-8") if changelog_path.is_file() else ""
    )
    return choose_stable_ref(
        head_version=version,
        changelog=changelog,
        merged_tags=list_merged_tags(cwd),
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args:
        print("usage: docs_pages.py", file=sys.stderr)
        return 2
    print(stable_ref(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
