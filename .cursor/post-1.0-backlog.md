# Post-1.0 backlog (from deep_review rounds)

Only genuinely open items live here, each with a one-line current status.
Entries verified fixed, decided, or moot are moved to
[`post-1.0-backlog-archive.md`](post-1.0-backlog-archive.md) with the commit
that closed them. Reconciled 2026-12-02, before the final 1.4.0 rc.

## Open

- **CFITSIO upstreaming.** 26 reports are drafted in
  [`extern/patches/UPSTREAM.md`](../extern/patches/UPSTREAM.md); none has been
  sent to HEASARC. Send them, and record each issue or PR link in its report.
  Each 1.4.x CFITSIO update drops the patches the new upstream release
  carries (and re-checks `src/torchfits/cpp_src/core/tile_parallel.cpp`).
- **rc4 validation** (blocks the final 1.4.0 tag: every result re-measured on
  the final rc and published in the harness and torchfits docs; rc3's x86_64
  CANFAR scorecard found the oversized native pool fixed in rc4):
  - GPU paths no CPU-only run has exercised: the `DevicePrefetcher` CUDA
    stream and event; `blocks` -> pinned -> CUDA
    (`test_blocks_to_cuda_through_the_prefetcher`); batched transform and
    augmentation parity on CUDA (and MPS on a Mac);
    `make_loader(device="cuda")`.
  - "GPU never idle": the four reference workloads (cutout classification,
    image-to-image, spectra, catalog rows) at <= 1.05x a perfect in-memory
    loader (`examples/bench_training_loop.py --device cuda --size gpu`), on
    the fastest CANFAR GPU and on a mid-range GPU.
  - Remote lane against real endpoints: CANFAR object storage (`s3://`),
    VOSpace (`vos:`), and staging `/arc/projects/<project>` -> `/scratch`
    (harness `canfar_remote_lane.sh`, `TFH_FS_SOURCE`); `$PROJECT` ->
    `$SLURM_TMPDIR` on an Alliance cluster if one is available.
  - Filtered reads on CPU-limited shared hosts: on CANFAR (8-CPU quota on a
    64-CPU node) `table_large_where` is 1.2-1.5x slower than 1.3.3 at the
    rc4 default of 8 threads, and faster with 1-2 (1.47 / 1.26 / 1.67 ms at
    1 / 2 / 8 threads, harness `thread-sweep` lane). GitHub x86_64, aarch64
    and macOS show rc3 faster than 1.3.3. Suspect: the pool's 100 us spin
    then sleep, against 1.3.3's ATen OpenMP pool spinning 200 ms. A fix found
    before 1.4.0 means an rc5.
  - Scorecards: re-run harness `final-1.4.0` on the final rc (it measured a
    pre-rc1 tree, so the `cli_*` cases predate the lazy CLI imports), and
    full scorecards on macOS arm64 and Linux aarch64
    (`pixi run scorecard --profile full --release torchfits==1.3.3`),
    published in harness `docs/benchmarks.md`.
  - Harness perf gate: re-measure the noise floor on a GitHub runner
    (`bench-gate`, noise-floor mode), then install the draft workflow
    `b681909a:docs/work/perf-gate.yml.draft` as the harness-pinned
    `.github/workflows/perf-gate.yml`.
  - Corpus gaps: DES, Euclid and Rubin samples if an archive serves them; a
    recorded hash for the Chandra HRC evt2 full-tier file; a harness parity
    note that fitsio 1.4.2 misreads a scaled `I` column next to a `J`
    column.
  - Publish harness numbers (with a `case_id`) for the `docs/performance.md`
    claims that have none: `mmap="auto"` vs forced, table `mmap=False` on a
    network filesystem, `open()` + `.data` vs `read()`, GPU `make_loader`
    reads, remote partial reads and parallel compressed writes; re-cite the
    guide's image/table cases from the 1.4 scorecard.
- **2.0: one native module?** `torchfits._core` exists so a header read did
  not dlopen libtorch through `_C`. Since 1.4.0 `_C` links no libtorch
  (importing it takes ~3 ms and does not import torch), so the split now only
  costs a second module, a build-id handshake and handle types that cannot
  cross. Measure, then fold `_core` into `_C` or keep it with a new reason.

## Decisions (in force)

- **Release line.** 1.4.0 is the last feature release of 1.x. 1.4.x
  releases carry only bug fixes (each with a regression test) and newer
  bundled CFITSIO. 2.0 is direct-to-GPU reads (storage -> GPU memory, GPU
  tile decoding). There is no 1.5.
- **Cloud backend.** `obstore` is the optional `torchfits[cloud]` extra for
  authenticated S3, GCS and Azure. No `fsspec`/`s3fs` dependency and no
  native SigV4 client; public and presigned URLs use torchfits' HTTP stack.
- **`imexpr` is dropped.** Pixel expressions belong in torch; the CLI
  recipes show the one-liner.
- **Windows is unsupported** and not pursued until a user asks for it.
  `torchfits._posix` and the manual `.github/workflows/windows.yml` lane
  exist; the native audit (file:line, LLP64 truncations, a platform layer)
  is `b681909a:docs/work/windows-port.md`.
- **`shape_cells=False`** stays the default through 1.x, and `NOT (...)`
  keeps SQL three-valued logic with nulls.
- **Decoded caches.** Both layouts ship (`fits` and `blocks`).
- **"GPU never idle"** means a training step fed by the torchfits loader
  from a warm local cache is within 1.05x of one fed by a perfect in-memory
  loader, with no more DataLoader workers than CPU cores.
- **Comparators** are those installable from conda-forge or PyPI; no
  Java/Rust/Julia lanes.
- **No 1.4.0 without fresh evidence** (2026-12-02). The final tag waits
  until every benchmark and validation run (scorecards on Linux x86_64,
  macOS arm64 and Linux aarch64, the exhaustive CPU/CUDA/MPS runs, the GPU
  paths and the remote lane) has run on the last rc and the harness and
  torchfits docs cite those results. A bug or regression they find is fixed
  in a new rc first.
- **Harness PR #6** merges after 1.4.0 is on PyPI (its smoke job installs
  the PyPI release).
- **CLI trim: keep `compress` / `decompress` / `arith`.** Decided 2026-11-28.
  They are not fpack/funpack/imarith clones to drop in favour of NumPy: waves
  1-3 hardened and extended them (atomic outputs, `-j`/`-J`, exact and
  saturating integer `arith`, `BUNIT` checks, fpack tile/quantize/dither/
  `-i2f` controls) and the docs and tests pin their contracts. Removing them
  would break scripts for no maintenance win, since they are thin layers over
  `torchfits.write(compress=...)` and the tensor readers.
- **`torchfits verify` is checksum verification plus a structural size check,
  and stays self-contained.** It walks a local uncompressed file's headers so
  a truncated file is an I/O error (`42df7d9`), and it must never shell out to
  `fitsverify`. Cross-checking its verdict against `fitsverify` belongs in
  torchfits-harness (`tests/test_verify_vs_fitsverify.py`).
- **World coordinates stay out.** WCS/catalog cutouts, units and source
  finding belong to other packages (`docs/roadmap.md`).
- **Spectroscopy / continuum transforms stay out.** They were deleted from
  torchfits (no deprecation); absorb-vs-new design belongs in the sibling
  astronomy stack repo.
