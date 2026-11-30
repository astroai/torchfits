// HCOMPRESS_1 tiles decoded and encoded concurrently must match the serial
// CFITSIO path byte for byte, for every H-compress parameter (PF-1/PF-2).
//
// CFITSIO's HCOMPRESS coder used to keep its bit-stream state in file-scope
// statics under the global CFITSIO lock, so the tile-parallel paths ran its
// tiles one at a time; extern/patches/cfitsio-4.7.0-h{,de}compress-reentrant
// moved that state into per-call structs. This check writes HCOMPRESS images
// with the scale and smooth parameters the Python API does not expose --
// lossless (scale 0), noise-relative (scale 2.5) and absolute (scale -8)
// quantization, smoothing on and off -- for 16- and 32-bit integers (the
// 32-bit ones take the 64-bit coder) and dithered floats, through
// core/tile_parallel at one thread and on the pool, and requires
//   * identical file bytes,
//   * identical pixels from full and cutout reads (smoothing runs on read),
//   * the source pixels back from every lossless integer image,
//   * the parallel paths to have been taken when the pool has >= 2 threads.
// Its pytest driver is tests/test_core_library.py::test_hcompress_tiles_are_byte_identical_in_parallel.
//
// Exit status: 0 if every check passed, 1 otherwise.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fitsio.h>
#include <unistd.h>  // mkdtemp (macOS declares it here, not in <cstdlib>)
#include "core/parallel.h"
#include "core/tile_parallel.h"
namespace d = torchfits::detail;
namespace c = torchfits::core;

namespace {

int failures = 0;

void fail(const std::string& what, int status) {
    std::fprintf(stderr, "FAIL %s (status %d)\n", what.c_str(), status);
    failures++;
}

std::string slurp(const std::string& path) {
    std::string out;
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        char buf[65536];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
        std::fclose(f);
    }
    return out;
}

constexpr long kNx = 300, kNy = 200;

struct Kind {
    const char* name;
    int bitpix;
    int datatype;
    size_t elem;
};

// One HCOMPRESS image HDU after an empty primary: 100 x 24 tiles (3 x 9).
void write_file(const std::string& path, const Kind& k, float scale, int smooth,
                const void* pixels) {
    // CFITSIO may use the input array as scratch: hand it a copy.
    std::vector<char> data(static_cast<const char*>(pixels),
                           static_cast<const char*>(pixels) + kNx * kNy * k.elem);
    fitsfile* f = nullptr;
    int st = 0;
    const std::string clobber = "!" + path;
    fits_create_file(&f, clobber.c_str(), &st);
    long none[1] = {0};
    fits_create_img(f, BYTE_IMG, 0, none, &st);
    fits_set_compression_type(f, HCOMPRESS_1, &st);
    long tile[2] = {100, 24};
    fits_set_tile_dim(f, 2, tile, &st);
    fits_set_hcomp_scale(f, scale, &st);
    fits_set_hcomp_smooth(f, smooth, &st);
    if (k.bitpix < 0) {
        fits_set_quantize_level(f, 4.0f, &st);
        fits_set_dither_seed(f, 17, &st);
    }
    long naxes[2] = {kNx, kNy};
    fits_create_img(f, k.bitpix, 2, naxes, &st);
    d::write_image_pixels(f, k.datatype, 1, kNx * kNy, data.data(), nullptr, &st);
    int close_status = 0;
    fits_close_file(f, &close_status);
    if (st || close_status) fail("write " + path, st ? st : close_status);
}

// Full image followed by a cutout crossing tile edges on both axes.
std::vector<char> read_file(const std::string& path, const Kind& k) {
    const long fp[2] = {7, 9}, lp[2] = {290, 190};
    const long cut = (lp[0] - fp[0] + 1) * (lp[1] - fp[1] + 1);
    std::vector<char> out((kNx * kNy + cut) * k.elem);
    fitsfile* f = nullptr;
    int st = 0;
    int anynul = 0;
    fits_open_diskfile(&f, path.c_str(), READONLY, &st);
    fits_movabs_hdu(f, 2, nullptr, &st);
    d::read_image_pixels(f, k.datatype, 1, kNx * kNy, nullptr, out.data(), &anynul, &st);
    long f2[2] = {fp[0], fp[1]}, l2[2] = {lp[0], lp[1]};
    d::read_image_subset(f, k.datatype, 2, f2, l2, nullptr, out.data() + kNx * kNy * k.elem,
                         &anynul, &st);
    int close_status = 0;
    fits_close_file(f, &close_status);
    if (st || close_status) fail("read " + path, st ? st : close_status);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir;
    if (argc > 1) {
        dir = argv[1];
    } else {
        char tmpl[] = "/tmp/torchfits-hcompress-parallel.XXXXXX";
        if (mkdtemp(tmpl) == nullptr) return 2;
        dir = tmpl;
    }
    d::set_tile_parallel_min_pixels(1);
    const bool pool = c::thread_count() >= 2;

    // A smooth background, a few sources and pseudo-random noise, so the
    // lossy scales and the smoothing both change pixels.
    std::vector<short> i16(kNx * kNy);
    std::vector<int> i32(kNx * kNy);
    std::vector<float> f32(kNx * kNy);
    unsigned int seed = 12345u;
    for (long y = 0; y < kNy; ++y) {
        for (long x = 0; x < kNx; ++x) {
            seed = seed * 1103515245u + 12345u;
            const int noise = static_cast<int>((seed >> 16) % 61) - 30;
            const long i = y * kNx + x;
            const int bump = ((x - 120) * (x - 120) + (y - 80) * (y - 80) < 100) ? 4000 : 0;
            i16[i] = static_cast<short>(1000 + x + 2 * y + bump + noise);
            i32[i] = 200000 + 37 * static_cast<int>(x) - 11 * static_cast<int>(y) + 50 * bump +
                     1000 * noise;
            f32[i] = 500.0f + 0.25f * static_cast<float>(x + bump) + 0.37f * static_cast<float>(noise);
        }
    }
    const Kind kinds[] = {
        {"i16", SHORT_IMG, TSHORT, sizeof(short)},
        {"i32", LONG_IMG, TINT, sizeof(int)},
        {"f32", FLOAT_IMG, TFLOAT, sizeof(float)},
    };
    const void* sources[] = {i16.data(), i32.data(), f32.data()};
    const float scales[] = {0.0f, 2.5f, -8.0f};

    int cases = 0;
    for (int ki = 0; ki < 3; ++ki) {
        const Kind& k = kinds[ki];
        for (float scale : scales) {
            std::vector<char> unsmoothed;
            for (int smooth = 0; smooth < 2; ++smooth) {
                const std::string tag = std::string(k.name) + " scale=" + std::to_string(scale) +
                                        " smooth=" + std::to_string(smooth);
                const std::string ser = dir + "/serial.fits";
                const std::string par = dir + "/parallel.fits";

                c::set_thread_limit(1);
                const auto w0 = d::tile_parallel_writes();
                write_file(ser, k, scale, smooth, sources[ki]);
                if (d::tile_parallel_writes() != w0) fail("thread limit 1 wrote in parallel: " + tag, 0);
                const auto r0 = d::tile_parallel_reads();
                const std::vector<char> serial_pixels = read_file(ser, k);
                if (d::tile_parallel_reads() != r0) fail("thread limit 1 read in parallel: " + tag, 0);

                c::set_thread_limit(0);
                const auto w1 = d::tile_parallel_writes();
                write_file(par, k, scale, smooth, sources[ki]);
                if (pool && d::tile_parallel_writes() == w1) fail("no parallel write: " + tag, 0);
                const auto r1 = d::tile_parallel_reads();
                const std::vector<char> parallel_pixels = read_file(ser, k);
                if (pool && d::tile_parallel_reads() < r1 + 2) fail("no parallel read: " + tag, 0);

                const std::string serial_bytes = slurp(ser);
                if (serial_bytes.empty() || serial_bytes != slurp(par)) fail("file bytes differ: " + tag, 0);
                if (serial_pixels != parallel_pixels) fail("pixels differ: " + tag, 0);
                if (k.bitpix > 0 && scale == 0.0f &&
                    std::memcmp(serial_pixels.data(), sources[ki], kNx * kNy * k.elem) != 0) {
                    fail("lossless image changed: " + tag, 0);
                }
                // The parameters must have reached the coder: a lossy scale
                // changes an integer image, and smoothing a lossy one.
                if (k.bitpix > 0 && scale != 0.0f &&
                    std::memcmp(serial_pixels.data(), sources[ki], kNx * kNy * k.elem) == 0) {
                    fail("lossy scale left the image unchanged: " + tag, 0);
                }
                if (smooth == 0) {
                    unsmoothed = serial_pixels;
                } else if (scale != 0.0f && unsmoothed == serial_pixels) {
                    fail("smoothing left the image unchanged: " + tag, 0);
                }
                ++cases;
            }
        }
    }
    std::printf("cases=%d pool=%d failures=%d\n", cases, c::thread_count(), failures);
    if (failures == 0) std::printf("all checks passed\n");
    return failures ? 1 : 0;
}
