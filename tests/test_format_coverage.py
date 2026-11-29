"""The FITS format coverage table is generated, and every row is backed.

docs/compatibility.md's "FITS format coverage" table is rendered from
``scripts/format_coverage.py``. This test is what keeps that honest:

* every test a row names exists (a renamed or deleted test fails here, so a
  feature cannot keep its "Supported" after losing its evidence);
* a supported row names at least one test, an unsupported one names none and
  says why;
* the page holds exactly what the script renders.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _coverage():
    spec = importlib.util.spec_from_file_location(
        "format_coverage", ROOT / "scripts" / "format_coverage.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves string annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _test_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test"):
                names.add(node.name)
    return names


def test_every_named_test_exists() -> None:
    cov = _coverage()
    missing = []
    cache: dict[str, set[str]] = {}
    for feature in cov.FEATURES:
        for node_id in feature.tests:
            file, _, name = node_id.partition("::")
            path = ROOT / file
            if not path.is_file():
                missing.append(f"{feature.feature}: {file} does not exist")
                continue
            names = cache.setdefault(file, _test_names(path))
            if name not in names:
                missing.append(f"{feature.feature}: {node_id} does not exist")
    assert not missing, "\n".join(missing)


def test_statuses_and_evidence_agree() -> None:
    cov = _coverage()
    problems = []
    for feature in cov.FEATURES:
        if feature.status in cov.SUPPORTED:
            if not feature.tests:
                problems.append(f"{feature.feature}: {feature.status} but no test")
        elif feature.status in cov.UNSUPPORTED:
            if feature.tests or not feature.notes:
                problems.append(
                    f"{feature.feature}: {feature.status} rows need a reason and no tests"
                )
        else:
            problems.append(f"{feature.feature}: unknown status {feature.status!r}")
    assert len(cov.FEATURES) >= 20
    assert not problems, "\n".join(problems)


def test_page_matches_the_script() -> None:
    cov = _coverage()
    text = cov.PAGE.read_text(encoding="utf-8")
    assert cov.replace_block(text, cov.render()) == text, (
        "docs/compatibility.md's format coverage table is stale; run "
        "`pixi run python scripts/format_coverage.py`"
    )
