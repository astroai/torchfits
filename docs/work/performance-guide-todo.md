# Performance guide: claims without a published number (DO-3)

Temporary list for `docs/performance.md` (delete when every item has a
number on a public page or a harness case with a published 1.4 run). The
public page states only what is backed; these are the gaps.

- **Harness scorecard is a 1.2.0rc1 run.** The image/table/cutout cases the
  guide links (`read_full`, `cutout_*`, `projection`, `row_slice`,
  `predicate_filter`, "Repeated cutouts") are published from
  `exhaustive_cpu_20261007_203905`. Re-cite once H5 publishes the 1.4
  scorecard.
- **`mmap="auto"` vs forced on/off.** The rule is documented
  (compatibility.md Defaults) but no number shows auto beating either
  forced mode; the harness transport matrix has mmap on/off rows, not auto.
- **Table `mmap=False` (parallel tiles).** "For filesystems where mapping is
  slow": no measurement on a network filesystem.
- **`open()` + `.data` vs `read()`.** The per-access dispatch cost is not
  measured on a public page.
- **`device="cuda"` reads and `make_loader(device=...)`.** No current
  numbers; `examples/bench_training_loop.py` exists (ML-5) but its GPU run
  (CANFAR) is not published. §0 item 8 needs it anyway.
- **Remote partial reads.** Numbers exist only in the 1.4.0 release-notes
  draft (cutout 74 ms / 0.3 MB cold vs 0.9 s download); the harness remote
  lane cases are linked without a published run of the current build.
- **Parallel compressed writes.** 195 ms vs 611 ms (RICE float32 4096^2)
  appears only in the release-notes draft; architecture.md has the 2-3.5x
  range. Fine as is, but a harness case id would be better.
