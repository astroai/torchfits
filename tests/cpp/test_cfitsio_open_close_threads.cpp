// Many threads opening, reading, creating and closing FITS files through
// CFITSIO at once -- the ThreadSanitizer harness for CFITSIO's own shared
// state (plan RE-2, PF-14).
//
// CFITSIO keeps process-wide tables that every open and close touches: the
// disk driver's handleTable, the shared FITSfile list, the error-message
// stack, and the dither random-number table that the first dithered
// (de)quantization fills. ThreadSanitizer found two races there: the FFLOCK
// macro wrote the global Fitsio_Pthread_Status from every thread, and
// drvrfile.c file_close() released its handleTable slot outside FFLOCK while
// a concurrent open scanned the table under it
// (extern/patches/cfitsio-4.7.0-pthread-status, -file-close-lock). The
// dither table used to be published before it was filled
// (cfitsio-4.7.0-randoms-publish): here every thread's first read is of a
// dithered image, released at once, so the table is first used concurrently.
// The memory driver's memTable had the same close-side race as handleTable,
// and mem_close_comp() read the slot's fileptr after releasing the slot
// (cfitsio-4.7.0-mem-close-lock): every round also creates and reads back a
// memory file in a caller buffer, a "mem://" file and a gzip file, which
// close through mem_close_keep(), mem_close_free() and mem_close_comp().
//
// Without a sanitizer it is a correctness check: every read equals the
// pixels the first thread got (and the integer image its source), and every
// file written reads back. Built with -fsanitize=thread, CFITSIO included:
//
//   g++ -std=c++20 -O1 -g -fsanitize=thread -I extern/cfitsio
//       tests/cpp/test_cfitsio_open_close_threads.cpp <cfitsio objects built with
//       -fsanitize=thread -D_REENTRANT> -lbz2 -lz -lcurl -lpthread
//
// it reports no race (it reported the races above before the patches).
// The runner (run_all.sh) builds it against the vendored CFITSIO archive.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
#include <fitsio.h>

namespace {

std::atomic<int> failures{0};

void fail(const std::string& what, int status) {
    std::fprintf(stderr, "FAIL %s (status %d)\n", what.c_str(), status);
    failures++;
}

constexpr long kNx = 120, kNy = 80;
constexpr int kThreads = 8;
constexpr int kRounds = 25;

std::vector<short> int_image() {
    std::vector<short> img(kNx * kNy);
    for (long i = 0; i < kNx * kNy; ++i) img[i] = static_cast<short>((i * 7919) % 3000);
    return img;
}

// The fixtures: an int16 RICE image, and float images quantized with
// subtractive dithering under RICE and HCOMPRESS. Written by a child
// process, so this process has never touched the dither table when the
// threads start.
int write_fixtures(const std::string& dir) {
    std::vector<short> img = int_image();
    std::vector<float> fimg(kNx * kNy);
    for (long i = 0; i < kNx * kNy; ++i) fimg[i] = 100.f + static_cast<float>((i * 31) % 97) * 0.37f;
    struct Spec {
        const char* name;
        int comptype;
        int bitpix;
    } specs[] = {{"int.fits", RICE_1, SHORT_IMG},
                 {"rice.fits", RICE_1, FLOAT_IMG},
                 {"hcomp.fits", HCOMPRESS_1, FLOAT_IMG}};
    for (const Spec& s : specs) {
        fitsfile* f = nullptr;
        int st = 0;
        const std::string path = "!" + dir + "/" + s.name;
        fits_create_file(&f, path.c_str(), &st);
        fits_set_compression_type(f, s.comptype, &st);
        long tile[2] = {kNx, 16};
        fits_set_tile_dim(f, 2, tile, &st);
        fits_set_quantize_level(f, 4.0f, &st);
        fits_set_dither_seed(f, 23, &st);
        long naxes[2] = {kNx, kNy};
        fits_create_img(f, s.bitpix, 2, naxes, &st);
        if (s.bitpix == SHORT_IMG) {
            std::vector<short> tmp(img);
            fits_write_img(f, TSHORT, 1, kNx * kNy, tmp.data(), &st);
        } else {
            std::vector<float> tmp(fimg);
            fits_write_img(f, TFLOAT, 1, kNx * kNy, tmp.data(), &st);
        }
        fits_close_file(f, &st);
        if (st) {
            std::fprintf(stderr, "FAIL fixture %s (status %d)\n", s.name, st);
            return 1;
        }
    }
    return 0;
}

// Read the compressed image of `path`; false on a CFITSIO error.
template <typename T>
bool read_all(const std::string& path, int datatype, std::vector<T>* out) {
    fitsfile* f = nullptr;
    int st = 0;
    int anynul = 0;
    out->assign(kNx * kNy, T{});
    fits_open_diskfile(&f, path.c_str(), READONLY, &st);
    fits_movabs_hdu(f, 2, nullptr, &st);
    long naxis2 = 0;
    fits_read_key(f, TLONG, "ZNAXIS2", &naxis2, nullptr, &st);
    fits_read_img(f, datatype, 1, kNx * kNy, nullptr, out->data(), &anynul, &st);
    int close_status = 0;
    fits_close_file(f, &close_status);
    if (st || close_status || naxis2 != kNy) {
        fail("read " + path, st ? st : close_status);
        return false;
    }
    return true;
}

// Release every thread at once so their first reads overlap.
class Gate {
public:
    void wait_open() {
        std::unique_lock<std::mutex> lock(m_);
        if (++arrived_ == kThreads) cv_.notify_all();
        cv_.wait(lock, [&] { return arrived_ == kThreads; });
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    int arrived_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string dir;
    if (argc > 1) {
        dir = argv[1];
    } else {
        char tmpl[] = "/tmp/torchfits-cfitsio-threads.XXXXXX";
        if (mkdtemp(tmpl) == nullptr) return 2;
        dir = tmpl;
    }
    const pid_t child = fork();
    if (child < 0) return 2;
    if (child == 0) _exit(write_fixtures(dir));
    int wstatus = 0;
    if (waitpid(child, &wstatus, 0) != child || !WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
        std::fprintf(stderr, "FAIL could not write the fixtures\n");
        return 1;
    }

    const std::vector<short> source = int_image();
    const std::string dithered[] = {dir + "/rice.fits", dir + "/hcomp.fits"};
    std::vector<std::vector<float>> first(kThreads * 2);
    Gate gate;
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            gate.wait_open();
            // First CFITSIO work of this process: dithered reads, overlapping.
            read_all(dithered[t % 2], TFLOAT, &first[t * 2]);
            read_all(dithered[(t + 1) % 2], TFLOAT, &first[t * 2 + 1]);
            std::vector<short> ints;
            std::vector<float> floats;
            for (int r = 0; r < kRounds; ++r) {
                if (read_all(dir + "/int.fits", TSHORT, &ints) && ints != source)
                    fail("int.fits pixels", 0);
                read_all(dithered[(t + r) % 2], TFLOAT, &floats);
                if (floats != first[t * 2 + (r % 2)]) fail("dithered pixels differ between reads", 0);

                // Create, write, close, reopen and delete a file of our own.
                const std::string own = dir + "/own" + std::to_string(t) + ".fits";
                fitsfile* f = nullptr;
                int st = 0;
                fits_create_file(&f, ("!" + own).c_str(), &st);
                long naxes[2] = {kNx, kNy};
                fits_create_img(f, SHORT_IMG, 2, naxes, &st);
                std::vector<short> tmp(source);
                fits_write_img(f, TSHORT, 1, kNx * kNy, tmp.data(), &st);
                fits_write_key(f, TINT, "ROUND", &r, nullptr, &st);
                fits_close_file(f, &st);
                if (st) fail("write " + own, st);
                f = nullptr;
                st = 0;
                int round = -1;
                fits_open_diskfile(&f, own.c_str(), READWRITE, &st);
                fits_read_key(f, TINT, "ROUND", &round, nullptr, &st);
                std::vector<short> back(kNx * kNy);
                int anynul = 0;
                fits_read_img(f, TSHORT, 1, kNx * kNy, nullptr, back.data(), &anynul, &st);
                if (st || round != r || back != source) fail("reopen " + own, st);
                fits_delete_file(f, &st);  // closes and removes it
                if (st) fail("delete " + own, st);

                // Memory files: one in a caller buffer (closes through
                // mem_close_keep), "mem://" (mem_close_free), a gzip file
                // written (mem_close_comp) and read back (mem_close_free).
                {
                    size_t memsize = 2880;
                    void* mem = std::malloc(memsize);
                    fitsfile* m = nullptr;
                    st = 0;
                    fits_create_memfile(&m, &mem, &memsize, 2880, std::realloc, &st);
                    fits_create_img(m, SHORT_IMG, 2, naxes, &st);
                    std::vector<short> img(source);
                    fits_write_img(m, TSHORT, 1, kNx * kNy, img.data(), &st);
                    fits_close_file(m, &st);
                    m = nullptr;
                    fits_open_memfile(&m, "membuf", READONLY, &mem, &memsize, 0, nullptr, &st);
                    std::vector<short> mback(kNx * kNy);
                    fits_read_img(m, TSHORT, 1, kNx * kNy, nullptr, mback.data(), &anynul, &st);
                    fits_close_file(m, &st);
                    std::free(mem);
                    if (st || mback != source) fail("memory file", st);

                    m = nullptr;
                    st = 0;
                    fits_create_file(&m, "mem://", &st);
                    fits_create_img(m, SHORT_IMG, 2, naxes, &st);
                    fits_close_file(m, &st);
                    if (st) fail("mem:// file", st);

                    const std::string gz = own + ".gz";
                    m = nullptr;
                    st = 0;
                    fits_create_file(&m, ("!" + gz).c_str(), &st);
                    fits_create_img(m, SHORT_IMG, 2, naxes, &st);
                    fits_write_img(m, TSHORT, 1, kNx * kNy, img.data(), &st);
                    fits_close_file(m, &st);
                    m = nullptr;
                    fits_open_file(&m, gz.c_str(), READONLY, &st);
                    std::fill(mback.begin(), mback.end(), 0);
                    fits_read_img(m, TSHORT, 1, kNx * kNy, nullptr, mback.data(), &anynul, &st);
                    fits_close_file(m, &st);
                    if (st || mback != source) fail("gzip file " + gz, st);
                    std::remove(gz.c_str());
                }

                // A failed open leaves an error message on the shared stack.
                fitsfile* missing = nullptr;
                st = 0;
                fits_open_diskfile(&missing, (dir + "/missing.fits").c_str(), READONLY, &st);
                if (st == 0) fail("opened a missing file", 0);
                fits_clear_errmsg();
            }
        });
    }
    for (auto& th : threads) th.join();
    // Every thread decoded each dithered image to the same pixels.
    for (int t = 0; t < kThreads; ++t) {
        const int a = t % 2, b = (t + 1) % 2;
        if (first[t * 2] != first[a] || first[t * 2 + 1] != first[b] || first[a].empty())
            fail("first dithered reads differ between threads", 0);
    }
    std::printf("threads=%d rounds=%d failures=%d\n", kThreads, kRounds, failures.load());
    if (failures.load() == 0) std::printf("all checks passed\n");
    return failures.load() ? 1 : 0;
}
