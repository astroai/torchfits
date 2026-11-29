// Concurrent tile-parallel reads and writes of compressed images (PF-1/PF-2).
//
// Six threads read and write RICE / GZIP_1 / GZIP_2 / HCOMPRESS / PLIO images at
// once through core/tile_parallel's entry points, each of which fans its own
// tiles out over the shared core pool (band reads on sibling handles, encodes
// stored in tile order). Every read is compared with the source pixels and
// every write with the serial (thread limit 1) bytes of the same image.
//
// It is the sanitizer harness for that code: built with the core sources and
// CFITSIO compiled with -fsanitize=thread (or address,undefined) it reports no
// race and no memory error. Its TSan reports used to be CFITSIO's own: the
// FFLOCK macro wrote the global Fitsio_Pthread_Status without the lock, and
// drvrfile.c file_close() cleared its handleTable slot outside FFLOCK while a
// concurrent open scanned the table under it (fixed by
// extern/patches/cfitsio-4.7.0-pthread-status and -file-close-lock;
// test_cfitsio_open_close_threads.cpp stresses those paths directly). HCOMPRESS
// tiles now run concurrently too (cfitsio-4.7.0-h{,de}compress-reentrant).
//
//   g++ -std=c++20 -O1 -g -fsanitize=thread -I src/torchfits/cpp_src -I extern/cfitsio \
//       -DTORCHFITS_CFITSIO_HAS_DISKFILE_FD=1 tests/cpp/test_tile_parallel_threads.cpp \
//       src/torchfits/cpp_src/core/{tile_parallel,parallel,fits_core}.cpp <cfitsio objects> \
//       -lbz2 -lz -lcurl -lpthread
//
// The runner (run_all.sh) builds it against the core library instead.
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <fitsio.h>
#include "core/parallel.h"
#include "core/tile_parallel.h"
namespace d = torchfits::detail;
namespace c = torchfits::core;

namespace {

std::atomic<int> failures{0};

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

// One compressed image HDU after an empty primary, 8-row tiles, seed 17.
void write_file(const std::string& path, int comptype, int bitpix, int datatype, void* data,
                long nx, long ny, float qlevel) {
    fitsfile* f = nullptr;
    int st = 0;
    const std::string clobber = "!" + path;
    fits_create_file(&f, clobber.c_str(), &st);
    long none[1] = {0};
    fits_create_img(f, BYTE_IMG, 0, none, &st);
    fits_set_compression_type(f, comptype, &st);
    long tile[2] = {nx, 8};
    fits_set_tile_dim(f, 2, tile, &st);
    fits_set_quantize_level(f, qlevel, &st);
    fits_set_dither_seed(f, 17, &st);
    long naxes[2] = {nx, ny};
    fits_create_img(f, bitpix, 2, naxes, &st);
    d::write_image_pixels(f, datatype, 1, nx * ny, data, nullptr, &st);
    int close_status = 0;
    fits_close_file(f, &close_status);
    if (st || close_status) fail("write " + path, st ? st : close_status);
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir;
    if (argc > 1) {
        dir = argv[1];
    } else {
        char tmpl[] = "/tmp/torchfits-tile-parallel.XXXXXX";
        if (mkdtemp(tmpl) == nullptr) return 2;
        dir = tmpl;
    }
    d::set_tile_parallel_min_pixels(1);  // fan out even these small images
    const long nx = 300, ny = 200;
    std::vector<short> img(nx * ny);
    std::vector<float> fimg(nx * ny);
    for (long i = 0; i < nx * ny; ++i) {
        img[i] = static_cast<short>((i * 7919) % 3000);
        fimg[i] = 1000.f + static_cast<float>((i * 31) % 97) * 0.37f;
    }
    const int codecs[] = {RICE_1, GZIP_1, GZIP_2, HCOMPRESS_1, PLIO_1};
    const int ncodecs = 5;
    auto ref_name = [&](const char* kind, int ci) {
        return dir + "/ref-" + kind + std::to_string(ci) + ".fits";
    };

    // Serial references (the input buffers are scratch for CFITSIO: copy).
    c::set_thread_limit(1);
    for (int ci = 0; ci < ncodecs; ++ci) {
        std::vector<short> tmp(img);
        write_file(ref_name("i", ci), codecs[ci], SHORT_IMG, TSHORT, tmp.data(), nx, ny, 0);
        if (codecs[ci] != PLIO_1) {
            std::vector<float> ftmp(fimg);
            write_file(ref_name("f", ci), codecs[ci], FLOAT_IMG, TFLOAT, ftmp.data(), nx, ny, 4.0f);
        }
    }
    c::set_thread_limit(0);
    std::vector<std::string> ref_bytes_i(ncodecs), ref_bytes_f(ncodecs);
    for (int ci = 0; ci < ncodecs; ++ci) {
        ref_bytes_i[ci] = slurp(ref_name("i", ci));
        ref_bytes_f[ci] = slurp(ref_name("f", ci));
    }

    std::vector<std::thread> threads;
    for (int t = 0; t < 6; ++t) {
        threads.emplace_back([&, t] {
            for (int it = 0; it < 4; ++it) {
                const int ci = (t + it) % ncodecs;
                const std::string src = ref_name("i", ci);
                fitsfile* f = nullptr;
                int st = 0;
                fits_open_diskfile(&f, src.c_str(), READONLY, &st);
                fits_movabs_hdu(f, 2, nullptr, &st);
                std::vector<short> out(nx * ny);
                int anynul = 0;
                d::read_image_pixels(f, TSHORT, 1, nx * ny, nullptr, out.data(), &anynul, &st);
                if (st || std::memcmp(out.data(), img.data(), out.size() * sizeof(short)))
                    fail("read " + src, st);
                long fp[2] = {7, 9}, lp[2] = {280, 190};
                std::vector<short> cut((lp[0] - fp[0] + 1) * (lp[1] - fp[1] + 1));
                d::read_image_subset(f, TSHORT, 2, fp, lp, nullptr, cut.data(), &anynul, &st);
                size_t k = 0;
                bool ok = st == 0;
                for (long y = fp[1]; y <= lp[1]; ++y)
                    for (long x = fp[0]; x <= lp[0]; ++x)
                        ok = ok && cut[k++] == img[(y - 1) * nx + (x - 1)];
                if (!ok) fail("subset " + src, st);
                int close_status = 0;
                fits_close_file(f, &close_status);

                const std::string wi = dir + "/w" + std::to_string(t) + ".fits";
                std::vector<short> tmp(img);
                write_file(wi, codecs[ci], SHORT_IMG, TSHORT, tmp.data(), nx, ny, 0);
                if (slurp(wi) != ref_bytes_i[ci]) fail("bytes " + wi, 0);
                if (codecs[ci] != PLIO_1) {
                    const std::string wf = dir + "/wf" + std::to_string(t) + ".fits";
                    std::vector<float> ftmp(fimg);
                    write_file(wf, codecs[ci], FLOAT_IMG, TFLOAT, ftmp.data(), nx, ny, 4.0f);
                    if (slurp(wf) != ref_bytes_f[ci]) fail("bytes " + wf, 0);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    const unsigned long long reads = d::tile_parallel_reads();
    const unsigned long long writes = d::tile_parallel_writes();
    std::printf("parallel reads=%llu writes=%llu failures=%d\n", reads, writes, failures.load());
    if (c::thread_count() >= 2 && (reads == 0 || writes == 0)) {
        std::printf("FAIL: the parallel paths were never taken\n");
        return 1;
    }
    if (failures.load() == 0) std::printf("all checks passed\n");
    return failures.load() ? 1 : 0;
}
