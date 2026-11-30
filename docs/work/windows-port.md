# Windows port (US-8): native audit and plan (temporary)

Windows is unsupported in 1.4.0rc1. This page is the checklist for the
native port before the final 1.4.0. It comes from a source-level audit;
nothing here has been built with MSVC yet. Paths are relative to
`src/torchfits/cpp_src/` (`P/`) unless stated otherwise. Line numbers are
as of commit c523980.

**Done in rc1 (Python):** `torchfits._posix` replaces every `os.pread` /
`os.pwrite` / `os.preadv` / `os.open` in the package. Where the POSIX calls
are missing it emulates them with `lseek` under a lock, adds `O_BINARY` to
every open, and does without `getuid`. `tests/test_posix_fallback.py` tests
this on Linux. `.github/workflows/windows.yml` is a manual lane: an MSVC
build, then the portable-I/O suites, then the full suite for information.
The fcntl locks already have a fallback (`_fcntl = None`), and the fork
handlers are already guarded with `hasattr`. HTTP partial reads stay off
where `os.pwrite` is missing (`remote_partial.partial_enabled`).

**Approach.** Add one platform layer, `P/platform_io.h`, covering map/unmap,
pread/pwrite, file identity and size, page or allocation granularity, and the
clocks. Route every call site through it, then fix the integer types. Today
`P/core/core_export.h` holds the only `_WIN32` guard (nothing tests
`_MSC_VER`), and ten `.cpp` files and two headers (`P/fits_detail.h`,
`P/fits_rw.h`) include `<unistd.h>`, `<sys/mman.h>` or `<fcntl.h>` with no
guard.

## 1. Truncation and overflow (real bugs on Windows, where `long` is 32 bits)

- [ ] `P/fits_file.cpp:752-774`, `:1292-1325`, `:1376-1411`: image writes
      hold `naxes` (and, in the first two, `nelements`) in `long`, so an
      image of 2^31 or more pixels is written short. Fix: `LONGLONG`,
      `fits_create_imgll`.
- [ ] `P/fits_bindings.cpp:1950-1954`: `ensure_c_contiguous_ndarray(view,
      static_cast<long>(nelem), ...)`. The copy is short, but the packer reads
      the full `nelem`, which is a heap over-read. Fix: make
      `P/nb_ndarray_utils.h:68-148` take `int64_t`.
- [ ] `fits_get_num_rows(long*)` truncates (`ffgnrw` casts the count to
      `(long)`). Sites: `P/table_reader_layout.cpp:190`,
      `P/table_ops.cpp:1162,1215,1294,1551`,
      `P/core/metadata_api.cpp:299-303`. Fix: use `fits_get_num_rowsll`, and
      make `nrows_` (`P/table_reader.h:211`) and the row API `int64_t`.
- [ ] `fits_get_img_size(long*)` at `P/core/metadata_api.cpp:255` (reached
      from `P/fits_file.cpp:819` and `P/core/metadata_api.cpp:743`). Fix:
      `fits_get_img_sizell`. The `read_shape` binding
      (`P/fits_bindings.cpp:2776-2788`) does not call it, but casts each
      `LONGLONG` axis to `long` (`P/core/metadata_api.cpp:618,639`). Fix:
      `int64_t` shapes.
- [ ] `fits_get_coltype(long*, long*)` at `P/table_reader_layout.cpp:241` and
      `P/table_ops.cpp:532`. In the reader the `> INT_MAX` check
      (`P/table_reader_layout.cpp:257-258`) runs after the truncation, so it
      cannot catch it; `P/table_ops.cpp` has no check. Fix:
      `fits_get_coltypell`, as `P/fits_rw.h:53` already does.
- [ ] `long * long` byte offsets overflow past 2 GiB (signed overflow is
      undefined behaviour). Sites:
      - `P/table_reader_mmap.cpp:320-359,638-645`
      - `P/table_reader_filter.cpp:435-755` (and `valid_indices` is
        `vector<long>`)

      Fix: `size_t`/`ptrdiff_t`, as `P/table_gather.h:106-153` does.
- [ ] `TableStreamWriter` row counts (`P/table_ops.h:63-64`,
      `P/table_ops.cpp:1549-1634`) and `P/table_types.h:40,50`. Fix: `int64_t`.
- [ ] `off_t` is 32 bits on MSVC. Sites:
      - `P/core/fits_core.h:100,204`, `P/core/fits_core.cpp:1247-1272`
      - `P/core/metadata_api.cpp:456`
      - `P/fits_file.h:200,292`,
        `P/fits_file.cpp:543-550,563-571,1649-1652,1682`
      - `P/table_reader.h:161`, `P/table_reader_layout.cpp:596`
      - `P/table_reader_buffered.cpp:192-228`, `P/ztable.cpp:511,965`
      - `P/fits_detail.h:404,442-443`

      Fix: `int64_t`. `st_size` from `fstat` is 32 bits too. Fix:
      `_fstat64` or `GetFileSizeEx`.
- [ ] The `TULONG` width is chosen from `sizeof(long)`
      (`P/table_reader_layout.cpp:391-400`,
      `P/core/tile_parallel.cpp:105`). Fix: take the width from TFORM.
- [ ] Guards that throw rather than truncate, but cap Windows reads and
      writes at 2^31:
      - `checked_nonnegative_*<long>` in `P/table_reader_read.cpp`,
        `P/table_reader_buffered.cpp` and `P/table_reader_layout.cpp`
      - the `numeric_limits<long>` checks in `P/table_ops.cpp`,
        `P/fits_bindings.cpp` and `P/fits_file.cpp`

      Fix: `int64_t`. The CFITSIO calls behind them already take `LONGLONG`.

These are acceptable: per-axis `long` arrays (`fits_read_subset`,
`fits_set_tile_dim`), CFITSIO internals declared by hand
(`P/core/tile_parallel.cpp:23-63`), and the `unsigned long` that
`ffcsum` itself uses for checksums.

## 2. POSIX-only APIs

| API | Sites | Windows |
|---|---|---|
| `mmap`/`munmap`, `msync` | `P/table_reader_mmap.cpp` (mmap 190, 561; munmap 591-899; msync 892), `P/table_reader_filter.cpp:53`, `P/fits_detail.h:445,493`, `P/fits_file.cpp:567,573,1666,1688`, `P/core/fits_core.cpp:1274,1278`, `P/hardware.cpp:41,51` | `CreateFileMapping`/`MapViewOfFile` behind one RAII class (extend `MMapHandle`, `P/hardware.h`); offsets aligned to `dwAllocationGranularity` (64 KiB); `FlushViewOfFile` + `FlushFileBuffers` |
| `madvise`/`posix_madvise` | `P/fits_detail.h:448,451`, `P/fits_file.cpp:1674,1679`, `P/table_reader_mmap.cpp:212`, `P/table_reader_filter.cpp:293` | no-op (or `PrefetchVirtualMemory`); each call is already behind an `#if defined` test of its `MADV_*` or `POSIX_MADV_*` flag, so it compiles out |
| `pread`/`pwrite`, `ssize_t` | `P/fits_file.cpp:546`, `P/core/fits_core.cpp:1258`, `P/core/metadata_api.cpp:456`, `P/table_reader_buffered.cpp:227`, `P/ztable.cpp:511,965` | `ReadFile`/`WriteFile` + `OVERLAPPED` on `_get_osfhandle(fd)` |
| `sysconf(_SC_PAGESIZE)` | `P/fits_detail.h:441`, `P/fits_file.cpp:562,1648`, `P/core/fits_core.cpp:1270` | `GetSystemInfo` |
| `open`/`close`/`fstat`, `O_CLOEXEC`/`O_NONBLOCK`, `S_ISREG` | `P/table_reader_layout.cpp:42,119-139,619`, `P/ztable.cpp:688-695,957-961`, `P/table_reader_mmap.cpp:184,539-554,592-900`, `P/table_reader_filter.cpp:51`, `P/hardware.cpp:20-27,43,55`, `P/core/fits_core.cpp:65,517-520,845,874,990,1237,1267`, `P/core/tile_parallel.cpp:143`, `P/core/metadata_api.cpp:457`, `P/fits_file.cpp:560,1510-1520,1644`, `P/fits_detail.h:439`, `P/fits_rw.h:214-216` (the `O_PATH` open at `P/core/fits_core.cpp:249` is Linux-only, OK) | `_open(..., _O_BINARY \| _O_NOINHERIT)` (text mode corrupts bytes), `_fstat64` |
| File identity (`st_mtim`, `st_ctim`, `st_ino`, `st_dev`) | `P/internal_utils.h:77-85`, `P/table_reader_layout.cpp:164-177`, `P/table_reader_mmap.cpp:553-555`, `P/core/fits_core.cpp:670-682`, `FileVersion` (`P/core/fits_core.h:97-109`) | `st_ino` is 0 and `st_mtime` has 1 s resolution on MSVC, which breaks cache identity; use `GetFileInformationByHandleEx` (`FileIdInfo`, `FILE_BASIC_INFO`) |
| `statfs`/`fstatfs` | `P/core/fits_core.cpp:649-666` | `GetVolumeInformationByHandleW` |
| `clock_gettime` | `P/core/fits_core.cpp:607-622` | `std::chrono` |
| `realpath`, `getcwd`, `PATH_MAX`, `path[0]=='/'` | `P/core/fits_core.cpp:268-269,335-341` (the `/proc` fast path at 248-267 is Linux-only, OK) | `std::filesystem` (drive letters, `\`) |
| `pthread_atfork` | `P/core/parallel.cpp:229` | `#ifndef _WIN32` |
| rename or unlink over an open file | `P/fits_bindings.cpp:2360-2374` (renameat2 is Linux-only, OK), `P/fits_rw.h:183` | Windows refuses while a reader has the file mapped: close the cached handles first, or use `ReplaceFileW` |
| `posix_memalign` | `P/native_tensor.h:183-186` | `_aligned_malloc` with a matching deleter |

## 3. Compiler

- [ ] `__builtin_bswap*` (`P/internal_utils.h:89-91`, `P/table_gather.h:90-94`):
      use `_byteswap_*` under `_MSC_VER`.
- [ ] `__builtin_*_overflow` (`P/table_reader_vla.cpp:116,174-176`,
      `P/ztable.cpp:97,103`): use `P/checked_arithmetic.h`.
- [x] `__attribute__((noinline))` (`P/internal_utils.h:112-116`) is already
      behind `__GNUC__`/`__clang__`, so MSVC gets an empty macro. It is only
      a speed hint; a `__declspec(noinline)` branch is optional.
- [ ] SIMD: MSVC never defines `__SSSE3__`, so x64 falls back to scalar
      byte swaps (correct, but slow). Fix: test `_M_X64` and include
      `<intrin.h>`.
- [ ] Vendored CFITSIO patches (`extern/patches/*randoms-publish*`,
      `*thread-safe-lazy-init*`): the non-GCC fallback for `__atomic_*` is a
      plain load or store, which is a data race on MSVC. Fix: use the
      `_Interlocked*` functions, or C11 atomics.

## 4. Build and wheels

- [ ] `pyproject.toml:99-100` sets `CMAKE_C/CXX_FLAGS=-O3`. This replaces
      MSVC's defaults (`/EHsc` is lost). Fix: move the flags into CMake
      behind `if(NOT MSVC)`, and use `/O2` there.
- [ ] `P/CMakeLists.txt:113-117`: `-mssse3` is added on `AMD64`. Fix: skip
      it under MSVC.
- [ ] `P/CMakeLists.txt:567-573`: `--whole-archive`. Fix: use
      `/WHOLEARCHIVE:` for MSVC.
- [ ] Nothing is exported from the shared `torchfits_core` (`CFITS_API` is
      empty, and the internal `ff*` functions are declared by hand). Fix:
      `WINDOWS_EXPORT_ALL_SYMBOLS`, or link CFITSIO statically into each
      `.pyd`.
- [ ] `$ORIGIN` rpath means nothing on Windows. Fix:
      `os.add_dll_directory` in `__init__.py`, or a delvewheel repair.
      `P/check_core_link.cmake` silently skips without `nm`; use `dumpbin`.
- [ ] CFITSIO dependencies: zlib (`find_package(ZLIB REQUIRED)` in both
      CMake files), and pthreads4w for `USE_PTHREADS` (the thread-safety
      patches use `pthread_mutex_*`). `extern/vendor.sh` needs Git Bash
      (`sha256sum`, `patch`, `curl`).
- [ ] CFITSIO's CMake writes an empty `unistd.h` into `CMAKE_SOURCE_DIR`,
      which under scikit-build is `P/`. This hides the missing POSIX calls
      in torchfits' own sources until link time. Fix: guard torchfits'
      includes first.
- [ ] `pyproject.toml` `[tool.cibuildwheel]` has no `windows` section.
      Fix: add one with `before-all` for zlib, bzip2 and pthreads4w, a
      delvewheel repair, and `win_amd64` builds (`cp311`, `cp312-abi3`).
      Then add the wheels to `build_wheels.yml`.

## Order

1. The build compiles: phases 4 and 3, plus the platform layer as stubs.
2. Phase 2 through the platform layer. Then make the manual lane green on
   `tests/test_posix_fallback.py`, `test_cache_store.py` and `test_sources.py`.
3. Phase 1 (the integer types). Add a test above 2^31 elements on a sparse
   file where the runner allows it.
4. Make the full suite green on Windows, build the wheels, move the lane into
   `ci.yml`, and drop "unsupported" from `docs/compatibility.md`,
   `docs/install.md` and the release notes.
