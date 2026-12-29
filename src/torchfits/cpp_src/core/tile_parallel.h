#pragma once

#include <utility>

// Parallel tile decoding and encoding for tile-compressed images.
//
// CFITSIO decodes and encodes the tiles of one compressed HDU one after the
// other, and a fitsfile handle is not safe to share between threads. Both
// directions are spread over the core pool (core/parallel.h) here:
//
// * Reads split the requested box into bands of whole tiles along its slowest
//   axis that spans more than one pixel, so each band is one contiguous slice
//   of the output. Each band is read by fits_read_subset() on a read-only
//   "sibling" handle of its own (a second open of the same file, checked to be
//   the same version as the caller's handle, and positioned on the same HDU),
//   so every pixel is produced by exactly the CFITSIO code a serial read runs.
//
// * Writes run CFITSIO's per-tile pipeline (imcomp_compress_tile, split at the
//   point where it hands the compressed bytes to the file) on pool threads and
//   store the tiles strictly in tile order on the caller's handle, so the heap
//   layout and every byte of the output match the serial write.
//
// Small requests stay serial on the caller's handle: below a measured minimum
// of decoded/encoded pixels, or with fewer than two tile bands, the functions
// are exactly the CFITSIO call they stand in for.

#include <atomic>
#include <cstdint>
#include <functional>

#include <fitsio.h>

#include "core/fits_core.h"

#include "core/core_export.h"

namespace torchfits {
namespace detail {

// Opens another read-only handle on the bytes `primary` reads (in any HDU
// position; the caller moves it). Returns nullptr when that is not possible:
// the band then falls back to the caller's handle, serially. The default opener
// (open_sibling_handle) handles plain local files; a caller reading through
// another driver -- a memory buffer, a sparse local copy -- can pass its own.
using SiblingOpener = std::function<fitsfile*(fitsfile* primary)>;

// Default opener: reopen the disk file `primary` reads, accept it only when it
// is the same file version (dev, inode, size, mtime, ctime of the descriptors),
// seed its HDU offsets from `primary` and move it to `primary`'s HDU with the
// same pixel scaling. nullptr for any other driver, a write handle, or a file
// that changed.
TORCHFITS_CORE_API fitsfile* open_sibling_handle(fitsfile* primary);

// The same, but the sibling must read `opened`: the version the caller's
// handle opened (FITSFile::open_version), not the version its descriptor
// shows now. Both descriptors fstat the same inode, so a file rewritten in
// place after the caller opened it passed the plain check, and the sibling
// decoded the new bytes with offsets copied from the old version's headers.
TORCHFITS_CORE_API fitsfile* open_sibling_handle(fitsfile* primary, const FileVersion& opened);

// fits_read_subset(fptr, datatype, fpixel, lpixel, inc = 1, nulval, out,
// anynul, status) with tile bands decoded concurrently when worthwhile.
// `naxis` is the length of fpixel / lpixel.
TORCHFITS_CORE_API int read_image_subset(fitsfile* fptr, int datatype, int naxis, long* fpixel,
                                         long* lpixel, void* nulval, void* out, int* anynul,
                                         int* status, const SiblingOpener& opener = {});

// fits_read_img(fptr, datatype, first, nelements, nulval, out, anynul,
// status), parallel when the range is whole planes of the slowest axis of a
// 1-3 D compressed image (a full read always is).
TORCHFITS_CORE_API int read_image_pixels(fitsfile* fptr, int datatype, LONGLONG first,
                                         LONGLONG nelements, void* nulval, void* out,
                                         int* anynul, int* status,
                                         const SiblingOpener& opener = {});

// fits_write_img (nulval == nullptr) or fits_write_imgnull, with the tiles of
// a whole-image write to a freshly created compressed HDU encoded
// concurrently. Byte-identical to the serial call. A band of whole tile rows
// along the slowest axis (`first` / `nelements` on tile-row boundaries, or
// ending at the image end) whose tiles were never written -- the streamed
// writes of torchfits.image.writer(), in order -- takes the same path.
TORCHFITS_CORE_API int write_image_pixels(fitsfile* fptr, int datatype, LONGLONG first,
                                          LONGLONG nelements, void* array, void* nulval,
                                          int* status);

// Tuning and observability (tests, benchmarks). The minimum is the number of
// pixels a request must decode or encode before it is split across threads.
// Read-only disk files whose file system prefers large I/O (Lustre and
// CephFS: 4 MiB) are read with pread() in blocks of that size, and others in
// blocks of 8 KiB, instead of through stdio (vendored CFITSIO patch
// readonly-read-ahead). Policy for files opened afterwards: 0 picks the
// block from st_blksize (the default), > 0 forces that many bytes (rounded
// down to a power of two), < 0 keeps stdio. Returns the previous policy.
// TORCHFITS_READ_BLOCK sets it when torchfits._core is imported.
TORCHFITS_CORE_API int64_t set_read_block_bytes(int64_t nbytes);
TORCHFITS_CORE_API int64_t read_block_bytes();

TORCHFITS_CORE_API void set_tile_parallel_min_pixels(int64_t pixels);
TORCHFITS_CORE_API int64_t tile_parallel_min_pixels();
// Requests that took the parallel path so far (reads, writes).
TORCHFITS_CORE_API uint64_t tile_parallel_reads();
TORCHFITS_CORE_API uint64_t tile_parallel_writes();
// Progress of one caller's native work (the CLI's --progress). A caller makes
// a slot current on its thread around the calls it watches; a tile-compressed
// image write adds the tiles it plans and stores to it (from whichever pool
// thread stores them), and checksum verification the bytes it sums. Each
// caller thread has its own slot, so concurrent writes (-J workers) never mix,
// and a poller reads `done` / `planned` while the work runs. With a slot, a
// write the parallel encoder declines (one thread, BZIP2_1, a small image) is
// stored band by band through CFITSIO -- the same bytes -- so it reports too.
struct ProgressSlot {
    std::atomic<uint64_t> done{0};
    std::atomic<uint64_t> planned{0};
};
TORCHFITS_CORE_API ProgressSlot* current_progress_slot();
TORCHFITS_CORE_API void set_current_progress_slot(ProgressSlot* slot);
// The most encoded-but-not-yet-stored tile bytes the last parallel write held
// at once (tiles are stored in order, so faster encoders' tiles wait).
TORCHFITS_CORE_API int64_t tile_parallel_last_write_pending_peak();

// fits_read_img(fptr, datatype, 1, nelements, NaN, out) of the current,
// uncompressed integer image HDU (BITPIX 8 or 16 as TFLOAT, 32 or 64 as
// TDOUBLE): its BSCALE/BZERO applied and its BLANK pixels NaN. The stored
// pixels are pread from `fd` at `data_offset` (where raw_pixel_span says they
// start) in pieces on the core pool, and
// each piece is swapped and converted by the routines fits_read_img calls
// (ffswap2..8, fffi1r4/fffi2r4/fffi4r8/fffi8r8) with the HDU's own scale,
// zero and null value, so the pixels are the same. Only from
// core::kParallelReadBytes of stored pixels up and with two or more threads;
// false otherwise, or on a read error (the caller then reads through
// CFITSIO). `blank` false (no integer BLANK: ScaleDetectionResult::blank)
// checks no pixel for the null value, as a read without a nulval.
TORCHFITS_CORE_API bool read_scaled_image_pieces(fitsfile* fptr, int fd, LONGLONG data_offset,
                                                 int bitpix, int datatype, LONGLONG nelements,
                                                 void* out, bool blank = true);

}  // namespace detail
}  // namespace torchfits
