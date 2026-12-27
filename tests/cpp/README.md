# `tests/cpp` — standalone C++ self-checks

Twelve small programs that exercise C++ behaviour the Python suite cannot reach
directly: SIMD byte-swaps, the `parallel_for` pool (nesting and fork safety),
CFITSIO's open-mode conflict contract, `FitsReader`'s thread safety, the
shared read cache's descriptor handling, tile-parallel compression (HCOMPRESS
parameters the Python API does not expose), CFITSIO's own thread safety, the
vendored RICE_1 decoders against CFITSIO's and CFITSIO's IO buffers when a
record does not load.

Each is a plain `main()` that **counts** its failures and returns non-zero,
deliberately framework-free so it can be compiled and run against a header or a
library in isolation. They do not use `assert`: under `-DNDEBUG` every `assert`
compiles to nothing, so an assert-based self-check prints "all checks passed"
and exits 0 having verified nothing at all (measured — see the audit ledger).

## Run them

```bash
pixi run dev            # once: builds the core library and CFITSIO under build/
tests/cpp/run_all.sh
```

The runner needs nothing but a C++ compiler and a `pixi run dev` build: it
locates the core library and CFITSIO's static archive under `build/`, writes the
FITS fixture the three file-based checks need with torchfits itself, builds all
of them, runs each **under a timeout**, and exits non-zero if any fails. It
prints `PASS` / `FAIL` / `BUILD FAILED` per check, and `TIMEOUT` /
`FAIL (exit 124)` for a check that never returns.

It also runs an extra check: the **x86_64 build of `test_bswap_helpers`,
executed under Rosetta**, because the byte-swap helpers have three `#if`
branches and a native build compiles only one. On Apple Silicon that is NEON,
so the SSSE3 branch — which `CMakeLists.txt` compiles into every x86_64 build
via `-mssse3` — would otherwise never be executed here. Set
`TORCHFITS_CPP_X86=0` to skip it; without an x86 runtime it is skipped with a
printed note. The AVX2 branch is not attempted (no shipped build enables it,
and Rosetta raises `SIGILL` on it here): `tests/test_simd_shuffle_masks.py`
checks both x86 mask tables statically, on any platform.

`CXX` selects the compiler (default `clang++`) and may include flags, the way
the pytest drivers read it (`CXX="c++ -pipe"` works).
`TORCHFITS_CPP_PYTHON` replaces the interpreter that writes the fixture and
runs each check (default `pixi run -q python`); the sanitizer workflow sets it
to `env LD_PRELOAD=<ASan runtime> python` so an instrumented build imports.
`TORCHFITS_CPP_CHECK_TIMEOUT` sets the per-check budget in seconds (default
180). The timeout is load-bearing, not defensive: the regression
`test_parallel_for_nesting` guards *is* a deadlock, so a regression makes that
check hang rather than fail.

## Nine of them also run under pytest

- `test_bracket_detection.cpp` — `tests/test_native_tree.py::test_native_cfitsio_bracket_detector_probe_runs`
  compiles and runs it, and asserts on its "all checks passed" line.
- `test_bswap_helpers.cpp` — `tests/test_native_tree.py::test_native_bswap_helpers_match_a_byte_wise_reference`
  compiles and runs it, and asserts on its exit status and summary line.
- `test_parallel_for_nesting.cpp` — `tests/test_cpp_self_checks.py::test_parallel_for_nesting_self_check`
  compiles it (with `core/parallel.cpp`) and runs it at pool sizes 1, 2, 4 and 8,
  so the deadlock regression in `parallel_for` is covered by `pytest tests/ -q`
  and not only by this runner (`tests/test_core_library.py::test_thread_pool_survives_worker_side_nesting`
  runs it too).
- `test_fitsreader_threads.cpp` — `tests/test_core_library.py::test_fitsreader_is_safe_to_share_across_threads`
  links it against the built core library and runs it on a synthetic MEF.
- `test_open_for_write_conflict.cpp` — `tests/test_core_library.py::test_cfitsio_readonly_handle_blocks_readwrite_open`
  links it against the built core library and runs it.
- `test_hcompress_parallel.cpp` — `tests/test_core_library.py::test_hcompress_tiles_are_byte_identical_in_parallel`
  links it against the built core library and runs it.
- `test_cfitsio_open_close_threads.cpp` — `tests/test_core_library.py::test_cfitsio_survives_concurrent_first_opens`
  links it against the built core library and runs it.
- `test_rice_decode_reference.cpp` — `tests/test_core_library.py::test_rice_decoders_match_cfitsio`
  links it against the built core library and runs it.
- `test_cfitsio_record_buffers.cpp` — `tests/test_core_library.py::test_cfitsio_never_uses_a_record_that_did_not_load`
  links it against the built core library and runs it.
- `test_cfitsio_tile_cache.cpp` — `tests/test_core_library.py::test_cfitsio_tile_cache_keeps_reads_apart`
  links it against the built core library and runs it.

The seven `test_core_library.py` drivers need the `build/` tree that `pixi run dev`
writes, and skip with that reason when it is absent (a plain `pip install`
links CFITSIO statically into the extension and keeps no build tree).

All drivers read `CXX` with `shlex.split`, so a value carrying flags
(`ccache c++`, `c++ -pipe`) works, and a `CXX` that cannot be run at all
**skips with a reason** instead of erroring. `tests/test_cpp_self_checks.py`
also guards the runner itself: a check cannot be dropped from the case table
without failing a test, and every `tests/<file>.py::<name>` this README cites
must exist.

`test_fork_after_pool.cpp` and `test_raw_fd_retry.cpp` stay behind the runner:
no pytest fixture builds them. `test_raw_fd_retry`'s Python half — the *cap* on
retained descriptors, which needs the whole extension — is
`tests/test_raw_fd_cap.py::test_shared_read_cache_does_not_retain_one_descriptor_per_path`.
Throughput and upstream-parity checks live in
[torchfits-harness](https://github.com/astroai/torchfits-harness), not here.

## What each one covers

| File | Covers | Needs a file argument |
|---|---|---|
| `test_bracket_detection.cpp` | `has_cfitsio_extended_filename_syntax`, including the `'['`-in-a-directory false positives | no |
| `test_bswap_helpers.cpp` | the big-endian→host byte-swaps in `internal_utils.h`: 19 sizes × 5 helpers × 4 source/destination alignments against a reference that moves bytes one at a time, plus a host-order pin tying the permutation to the FITS convention. Prints which SIMD branch compiled in, because a silent no-op branch would still "pass". | no |
| `test_parallel_for_nesting.cpp` | `core::parallel_for` nesting (a deadlock regression), that the outer chunks tile the range exactly once, and error propagation from both top-level and nested bodies | no |
| `test_fork_after_pool.cpp` | that a child forked after the pool has started can still run `parallel_for` | no |
| `test_open_for_write_conflict.cpp` | the CFITSIO contract `open_fits_for_write` relies on: a held READONLY handle makes a READWRITE open return `FILE_NOT_OPENED` (104) | yes |
| `test_fitsreader_threads.cpp` | one `FitsReader` shared by 4 threads — CFITSIO keeps one mutable current-HDU cursor per handle, so unlocked queries could interleave into another HDU's answer. The full shape vector is compared, not just its first axis. | yes (≥ 2 usable HDUs) |
| `test_tile_parallel_threads.cpp` | six threads reading and writing tile-compressed images through `core/tile_parallel` (PF-1/PF-2) at once: every read equals the source pixels and every write the serial bytes. The sanitizer harness for that code (its header gives the `-fsanitize=thread` build); the same behaviour runs under pytest as `tests/test_tile_parallel.py::test_concurrent_compressed_reads_and_writes`. | no (writes its own files) |
| `test_hcompress_parallel.cpp` | `HCOMPRESS_1` through `core/tile_parallel` at one thread and on the pool, for the scale (0, 2.5 relative, -8 absolute) and smooth parameters the Python API does not expose, on `int16`, `int32` (the 64-bit coder) and dithered `float32`: identical file bytes, identical full and cutout pixels (smoothing runs on read), lossless images unchanged, and the lossy parameters demonstrably applied. Linked against a CFITSIO whose HCOMPRESS coder still shares its statics (lock removed), it fails. | no (writes its own files) |
| `test_cfitsio_open_close_threads.cpp` | eight threads whose first CFITSIO calls -- dithered reads, so the dither table is first filled concurrently -- start together, then open, read, create, reopen, delete and fail to open files in a loop, and create and read back memory, `mem://` and gzip files. The ThreadSanitizer harness for CFITSIO's process-wide state (its header gives the build): before `extern/patches/cfitsio-4.8.0-pthread-status`, `-file-close-lock`, `-randoms-publish` and `-thread-safe-lazy-init` it reported ~950 races, after them none; with every patch but `-mem-close-lock` the memory-file round reports 143, with it none. Without a sanitizer it checks that every read agrees across threads and every file reads back. | no (writes its own files, in a forked child) |
| `test_rice_decode_reference.cpp` | the RICE_1 decoders `extern/patches/cfitsio-4.8.0-ricecomp-word-decode` gives GCC and Clang builds, against a copy of CFITSIO's byte-wise decoders, on ~250k streams of 8-, 16- and 32-bit pixels: valid ones from `fits_rcomp*` (constant, noise, full range, extremes, ramps, cosmic-ray spikes; 0-4097 pixels, six block sizes), every prefix of them, trailing junk, random and corrupt streams (block sizes 0 and -1), long zero runs. Every call must agree on status, CFITSIO messages and output bytes, leave its input unchanged, and valid streams must give their pixels back. A decoder that trusts one bit too many of its register fails 3,738 of them. | no |
| `test_cfitsio_record_buffers.cpp` | CFITSIO's IO buffers when a record does not load, and when `fits_flush_buffer(f, 1)` empties them (`extern/patches/cfitsio-4.8.0-read-error-record`, `cfitsio-4.8.0-write-failure-position`, `cfitsio-4.8.0-write-partial-final-record`, `cfitsio-4.8.0-insert-block-failure`). Its byte routines (`ffgbyt`, `ffgbytoff`, `ffpbyt`, `ffpbytoff`) called without a move (`ffmbyt`) while the current buffer holds no record -- after a failed load on a read-only file cut short and put back, and after the flush -- must read the bytes at the file position (the error while the record is missing) and write there and nowhere else. On a file open for writing, a write retried after its record failed to load, writes (buffered, direct, in groups) that run into such a record, and a direct write that a file size limit stops partway must change nothing on disk but the bytes written before the failure; so must a flush that the limit stops partway, and a write made after it must land in its own record. Opened for writing, a file that ends inside a record (cut at the end of its data or inside its fill, or with stray bytes after its last record) must be padded when an edit closes it, let its header grow, and take an appended HDU that reads back; a header that would have to grow over a data unit cut inside its data must fail and leave the data that is there as it was. Each of the twenty cases runs in a forked child. Against CFITSIO `develop` seventeen fail (other bytes, a crash, the primary header overwritten, a record rewritten with the bytes a failed read left or with bytes from elsewhere in the file, an appended HDU that does not read, a file that no longer opens). | no (writes its own files) |
| `test_cfitsio_tile_cache.cpp` | CFITSIO's cache of decompressed tiles (`extern/patches/cfitsio-4.8.0-ztiles-cached`): reads of the same pixels through one handle with another null value, another scaling or null flags. With CFITSIO 4.8.0 the first two return the pixels of the read before them, and the third crashes. | no (writes its own files) |
| `test_raw_fd_retry.cpp` | that `get_shared_raw_fd` does not memoise a *failed* open: `chmod` the file unreadable (which leaves inode, size and mtime — the identity the invalidation watches — untouched), then make it readable again and require a live descriptor on the next call. Skips as root, where `chmod` cannot make `open` fail. | yes |

`test_parallel_for_nesting`, `test_fork_after_pool`, `test_fitsreader_threads`
and `test_raw_fd_retry` are regressions for real defects that were measured,
not hypothesised; each file's header records the measurement.
