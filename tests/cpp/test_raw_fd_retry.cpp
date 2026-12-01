// Standalone self-check: a failed raw-fd open must not be latched in the cache.
//
// get_shared_raw_fd() memoises the descriptor in SharedReadMeta so the next
// read skips an open() syscall. It used to memoise the *failure* too: the
// holder was created unconditionally and an fd of -1 was as good a cache
// entry as any, so one open() that failed left that path on the slow
// CFITSIO path for the rest of the process -- with nothing to clear it except
// a stat identity change. Releasing descriptor capacity leaves the identity
// unchanged, including ctime.
//
// Measured before the fix: after the first failing open the second call
// returned fd = -1 forever, even with descriptors available again.
//
// Temporarily lower this subprocess's soft descriptor limit to prevent new
// opens without touching the fixture or allocating descriptors.
//
// No `assert`, for the reason tests/cpp/README.md gives: under -DNDEBUG an
// assert-based check compiles to nothing and exits 0 having verified nothing.
// Failures are counted and returned.
//
// Build (needs the torch-free core library + CFITSIO -- see run_all.sh):
//   c++ -std=c++17 -I src/torchfits/cpp_src -I <cfitsio/include> \
//       tests/cpp/test_raw_fd_retry.cpp -L<cfitsio/lib> -lcfitsio \
//       <libtorchfits_core> -Wl,-rpath,<dirs> -o /tmp/probe
// Run: /tmp/probe <a readable FITS file>
#include <sys/resource.h>

#include <cstdio>
#include <string>

#include "core/fits_core.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <readable fits file>\n", argv[0]);
        return 2;
    }
    const std::string path(argv[1]);
    auto meta = torchfits::detail::get_shared_meta_for_path(path);
    struct rlimit saved {};
    if (getrlimit(RLIMIT_NOFILE, &saved) != 0) {
        perror("getrlimit");
        return 2;
    }
    struct rlimit capped = saved;
    capped.rlim_cur = 0;
    if (setrlimit(RLIMIT_NOFILE, &capped) != 0) {
        perror("setrlimit");
        return 2;
    }
    auto denied = torchfits::detail::get_shared_raw_fd(meta, path);
    if (setrlimit(RLIMIT_NOFILE, &saved) != 0) {
        perror("restore descriptor limit");
        return 2;
    }

    const bool denied_as_expected = !denied || denied->fd == -1;
    printf("  %s  exhausted descriptor limit yields no usable fd\n",
           denied_as_expected ? "ok  " : "FAIL");

    auto granted = torchfits::detail::get_shared_raw_fd(meta, path);
    const bool retried = granted && granted->fd != -1;
    printf("  %s  the next read re-opens it (fd = %d)\n", retried ? "ok  " : "FAIL",
           granted ? granted->fd : -1);
    if (denied_as_expected && retried) {
        printf("all checks passed\n");
        return 0;
    }
    return 1;
}
