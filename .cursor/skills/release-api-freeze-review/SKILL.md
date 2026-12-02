---
name: release-api-freeze-review
description: Pre-release feature and public API freeze audit for torchfits. Inventories exports, cross-checks docs/parity/examples against code and tests, verifies release gates and benchmark claims. Use for feature freeze, API freeze, a minor release's first rc, pre-release review, or public API audit before tagging.
disable-model-invocation: true
---

# Release API freeze review (torchfits)

Use before a minor release's first rc (`X.Y.0rc1`), when the release claims
**feature-freeze** and **API-freeze**. Patch releases add no public API.

## Outputs

Write findings to `.cursor/reviews/release-api-freeze-<version>.md`
(gitignored; keep product docs under `docs/` free of freeze audit dumps) with sections:

1. **Verdict** — Ship / Ship with notes / Block
2. **Blocking** — must fix before tag
3. **Should-fix** — fix before tag if time allows
4. **Defer to next minor** — document only
5. **Evidence gaps** — parity rows without tests

## Phase 1 — Public surface inventory

```bash
pixi run --frozen python .cursor/skills/release-api-freeze-review/scripts/inventory_public_api.py
```

- Compare script output to `docs/api.md` Quick Paths and `src/torchfits/__init__.py` `__all__`
- Flag: undocumented exports, documented-but-missing symbols, deprecated aliases without notice
- Check every lazy namespace in `_NAMESPACES` and every root function in
  `_ROOT_FUNCTIONS` (`src/torchfits/__init__.py`); read both from the source,
  not from this file

## Phase 2 — Docs contract

Read and cross-check:

| Doc | Check |
|---|---|
| `README.md` | No out-of-scope claims; performance claims link to torchfits-harness rather than restating numbers |
| `docs/api.md` | Every Quick Path entry resolves; env vars documented |
| `docs/compatibility.md` | The format coverage table is generated (`scripts/format_coverage.py --check`) and each **Supported** row names passing tests |
| `docs/examples.md` | Every example path exists and runs |
| `docs/changelog.md` | Unreleased section matches diff |
| Version files | `pyproject.toml`, `pixi.toml`, `packaging/conda/recipe.yaml` and `src/torchfits/__init__.py` agree with `scripts/torch_support.json` (`pixi run check-lane`) |

Run: `pixi run pytest tests/test_docs_integrity.py -q`

## Phase 3 — Behavior & defaults

Audit high-impact defaults (breaking if changed post-freeze):

- `read(..., scale_on_device=True)`, `mmap="auto"`, `device="cpu"`
- `table.read(..., where=)` pushdown policy env vars
- GPU integer paths (signed-byte, unsigned convention)
- Deprecations: any alias kept for compatibility is documented with its replacement

## Phase 4 — Release gates

```bash
pixi run release-gate   # includes tests/test_examples_runner.py, docs-contract, docs-links
```

## Phase 5 — Benchmark claims

- Every performance number in `README.md` and `docs/` cites a
  torchfits-harness run (same host, same `case_id`); this repo publishes no
  benchmark tables of its own.

## Phase 6 — Freeze verdict

| Criterion | Pass? |
|---|---|
| No undocumented public exports | |
| Parity Supported rows backed by tests | |
| release-gate green | |
| Examples runnable | |
| Version/changelog aligned | |
| No README/docs scope creep (WCS/sphere/HEALPix) | |

**API-freeze rule:** After this review passes, only bugfixes and doc corrections until tag — no new public symbols or signature changes without a new rc and a changelog entry.

## Companion reviews (run separately)

- A bug review and a security review of the diff since the last release tag,
  with whatever review tool the agent provides; this skill covers the API
  surface only.
