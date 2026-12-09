"""Stable-docs ref selection (scripts/docs_pages.py).

The 1.4.0 docs run started on the release push, before ``v1.4.0`` existed,
and ``git describe`` therefore checked out ``v1.3.3``. Stable pages still
serve that changelog. These tests lock the replacement rule.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import docs_pages  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_git_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def _release_tree(
    cwd: Path,
    version: str,
    *,
    unreleased: str = "",
    older: str = "",
) -> None:
    (cwd / "pyproject.toml").write_text(
        f'[project]\nversion = "{version}"\n', encoding="utf-8"
    )
    notes = f"## [{version}] — 2026-12-06\n\nNotes for {version}.\n"
    (cwd / "docs").mkdir(exist_ok=True)
    (cwd / "docs" / "changelog.md").write_text(
        f"# Changelog\n\n## Unreleased\n\n{unreleased}{notes}{older}",
        encoding="utf-8",
    )


def _init(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "tests@example.com")
    _git(tmp_path, "config", "user.name", "Tests")


def test_release_commit_without_its_tag_is_stable_head() -> None:
    """The 1.4.0 failure: final notes are stamped, the tag is not there yet."""
    changelog = (
        "# Changelog\n\n## Unreleased\n\n## [1.4.0] — 2026-12-06\n\n"
        "Final release.\n\n## [1.4.0rc4] — 2026-12-03\n\n"
        "## [1.3.3] — 2026-11-20\n"
    )
    assert (
        docs_pages.choose_stable_ref(
            head_version="1.4.0",
            changelog=changelog,
            merged_tags=["v1.3.3", "v1.4.0rc4", "v1.3.3rc1"],
        )
        == "HEAD"
    )


def test_tagged_release_stays_on_the_tag_once_main_moves_on() -> None:
    changelog = (
        "# Changelog\n\n## Unreleased\n\n### Fixed\n- docs: Later work\n\n"
        "## [1.4.0] — 2026-12-06\n\nFinal release.\n"
    )
    assert (
        docs_pages.choose_stable_ref(
            head_version="1.4.0",
            changelog=changelog,
            merged_tags=["v1.4.0", "v1.4.0rc4", "v1.3.3"],
        )
        == "v1.4.0"
    )


def test_prerelease_checkout_keeps_the_previous_final_tag() -> None:
    changelog = "# Changelog\n\n## Unreleased\n\n### Fixed\n- io: In flight\n\n"
    assert (
        docs_pages.choose_stable_ref(
            head_version="1.4.0rc5",
            changelog=changelog,
            merged_tags=["v1.4.0rc4", "v1.3.3", "v1.1.0b1"],
        )
        == "v1.3.3"
    )


def test_version_sort_not_lexicographic() -> None:
    assert (
        docs_pages.choose_stable_ref(
            head_version="1.10.0rc1",
            changelog="# Changelog\n\n## Unreleased\n\nWork.\n",
            merged_tags=["v1.9.0", "v1.10.0"],
        )
        == "v1.10.0"
    )


def test_no_tags_builds_head() -> None:
    assert (
        docs_pages.choose_stable_ref(
            head_version="0.1.0",
            changelog="# Changelog\n\n## Unreleased\n\n",
            merged_tags=[],
        )
        == "HEAD"
    )


def test_unstamped_final_version_does_not_claim_head(tmp_path: Path) -> None:
    """A version bump without a stamped section stays on the previous tag."""
    _init(tmp_path)
    _release_tree(tmp_path, "1.3.3")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "chore(release): torchfits 1.3.3")
    _git(tmp_path, "tag", "v1.3.3")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nversion = "1.4.0"\n', encoding="utf-8"
    )
    _git(tmp_path, "commit", "-qam", "chore: bump version before the notes")
    assert docs_pages.stable_ref(tmp_path) == "v1.3.3"


def test_git_history_matches_the_1_4_0_race_then_the_followup(tmp_path: Path) -> None:
    _init(tmp_path)
    _release_tree(tmp_path, "1.3.3")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "chore(release): torchfits 1.3.3")
    _git(tmp_path, "tag", "v1.3.3")

    _release_tree(
        tmp_path,
        "1.4.0rc4",
        unreleased="### Fixed\n- io: Candidate fix\n\n",
        older="## [1.3.3] — 2026-11-20\n\n",
    )
    _git(tmp_path, "commit", "-qam", "chore(release): torchfits 1.4.0rc4")
    _git(tmp_path, "tag", "v1.4.0rc4")

    _release_tree(
        tmp_path,
        "1.4.0",
        older="## [1.4.0rc4] — 2026-12-03\n\n## [1.3.3] — 2026-11-20\n\n",
    )
    _git(tmp_path, "commit", "-qam", "chore(release): torchfits 1.4.0")
    # Tag not created yet: this is the docs.yml checkout of the release push.
    assert docs_pages.stable_ref(tmp_path) == "HEAD"

    _git(tmp_path, "tag", "v1.4.0")
    assert docs_pages.stable_ref(tmp_path) == "v1.4.0"

    _release_tree(
        tmp_path,
        "1.4.0",
        unreleased="### Fixed\n- docs: Later work\n\n",
        older="## [1.4.0] — 2026-12-06\n\n## [1.3.3] — 2026-11-20\n\n",
    )
    _git(tmp_path, "commit", "-qam", "fix(docs): later work")
    assert docs_pages.stable_ref(tmp_path) == "v1.4.0"

    # A higher tag that is not an ancestor of main must not win.
    _git(tmp_path, "checkout", "-q", "-b", "side")
    _release_tree(tmp_path, "9.9.9")
    _git(tmp_path, "commit", "-qam", "chore(release): torchfits 9.9.9")
    _git(tmp_path, "tag", "v9.9.9")
    _git(tmp_path, "checkout", "-q", "main")
    assert docs_pages.stable_ref(tmp_path) == "v1.4.0"


def test_pages_script_asks_the_helper() -> None:
    text = (ROOT / "scripts" / "build_docs_pages.sh").read_text(encoding="utf-8")
    assert 'python "$ROOT/scripts/docs_pages.py"' in text
    workflow = (ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8")
    assert "fetch-tags: true" in workflow
    assert "git fetch origin --tags --force" in workflow
