// CFITSIO's IO buffers when a record does not load, and when
// fits_flush_buffer(f, 1) empties them.
//
// The byte routines -- ffgbyt and ffgbytoff read, ffpbyt and ffpbytoff
// write -- copy at the current file position, through the current buffer, at
// an offset worked out from the record that buffer holds. A buffer can hold no
// record (record number -1): fits_flush_buffer(f, 1) leaves every buffer so,
// and a record whose read fails leaves its buffer so
// (extern/patches/cfitsio-4.7.0-read-error-record). The four routines reloaded
// the current buffer only when there was none, so a copy made from either
// state without a move (ffmbyt) first worked out a negative length from the
// record -1. Every CFITSIO caller moves first, and so does torchfits; the
// first six cases call the routines straight after each state, with the error
// status cleared, and require the bytes at the file position, or an error
// while the record cannot be read.
//
// CFITSIO also kept a record whose read failed as loaded. A retried read was
// fixed on read-only files; on a file open for writing, a write into such a
// record -- retried, or the rest of a write that ran into it -- marked the
// bytes the failed read left as modified, so they were written over the
// record. Four cases fail a record load on a file open for writing (the file
// is cut short behind the handle, then put back) and require that nothing but
// the bytes written before the failure changes on disk; a fifth makes a long
// write fail partway (a file size limit), after which ffpbyt read its last
// record from wherever the failed write left the file; a sixth makes the
// write of a modified buffer fail the same way (ffbfwt, in a flush), which
// CFITSIO counted as made, so the next access did not seek.
//
// The last eight open for writing a file that ends inside a record, whose
// last record CFITSIO loaded with a read that failed: cut at the end of its
// data or inside its fill, with stray bytes after its last record, or cut
// inside its data. An edit must pad the last record when it closes the
// file, a header must grow over a stray byte, and an HDU appended after
// stray bytes or after a data unit without its fill must read back. A
// header that would have to grow over a data unit cut inside its data must
// fail, and leave the data that is there as it was (ffiblk moved the data
// unit's address even when moving its blocks failed).
//
// Measured against CFITSIO develop, seventeen of the twenty fail: the reads
// return other bytes or crash; the writes after the flush land elsewhere
// (over the primary header, or across some 19,850 bytes of the data); a
// write into a record whose load failed rewrites 2,784 to 2,880 bytes of
// that record, and a retried one 2,859; the long write that fails rewrites
// the 2,680 bytes after it; the flush that fails writes 100 bytes of one
// record at the start of another, and a write after it 2,869 bytes from
// elsewhere in the file; the appends fail (NO_BITPIX) or leave a second HDU
// that does not read; the header grows over the cut data unit, and leaves a
// file that does not open or whose data is wrong from byte 11,620. The
// edits and the header growth over a stray byte pass, because develop keeps
// the failed load's buffer as loaded; with only the fix for that
// (read-error-record), they fail. Each case runs in a forked child, so a
// crash fails that case alone.
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <fitsio.h>

// CFITSIO's internal byte routines (fitsio2.h, which has no C++ linkage
// guards). The core library exports them; torchfits calls ffgbyt and ffpbyt.
extern "C" {
int ffgbyt(fitsfile* fptr, LONGLONG nbytes, void* buffer, int* status);
int ffgbytoff(fitsfile* fptr, long gsize, long ngroups, long offset, void* buffer, int* status);
int ffpbyt(fitsfile* fptr, LONGLONG nbytes, void* buffer, int* status);
int ffpbytoff(fitsfile* fptr, long gsize, long ngroups, long offset, void* buffer, int* status);
}

namespace {

constexpr int kReportEof = 0;     // REPORT_EOF in fitsio2.h
constexpr int kIgnoreEof = 1;     // IGNORE_EOF
constexpr long kRecord = 2880;    // IOBUFLEN
constexpr long kDataBytes = 20 * kRecord;

int failures = 0;  // per process: each case runs in its own child

void fail(const std::string& what, int status) {
    std::fprintf(stderr, "FAIL %s (status %d)\n", what.c_str(), status);
    failures++;
}

unsigned char pattern(long i) { return static_cast<unsigned char>((i * 131 + 7) & 0xFF); }

// Bytes to write: never equal to the pattern they replace.
std::vector<unsigned char> mine(long first, long n) {
    std::vector<unsigned char> v(n);
    for (long k = 0; k < n; ++k) v[k] = static_cast<unsigned char>(~pattern(first + k));
    return v;
}

// A primary HDU of n (kDataBytes) unsigned bytes, byte i of the data unit
// being pattern(i). Returns the data unit's offset in the file, or -1.
long write_fixture(const std::string& path, long n = kDataBytes) {
    std::remove(path.c_str());
    fitsfile* f = nullptr;
    int st = 0;
    long naxes[1] = {n};
    std::vector<unsigned char> data(n);
    for (long i = 0; i < n; ++i) data[i] = pattern(i);
    fits_create_file(&f, path.c_str(), &st);
    fits_create_img(f, BYTE_IMG, 1, naxes, &st);
    fits_write_img(f, TBYTE, 1, n, data.data(), &st);
    LONGLONG headstart = 0, datastart = 0, dataend = 0;
    fits_get_hduaddrll(f, &headstart, &datastart, &dataend, &st);
    fits_close_file(f, &st);
    if (st) {
        fail("write " + path, st);
        return -1;
    }
    return static_cast<long>(datastart);
}

std::vector<char> file_bytes(const std::string& path) {
    std::vector<char> bytes;
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return bytes;
    char chunk[4096];
    size_t n;
    while ((n = std::fread(chunk, 1, sizeof chunk, fp)) > 0) bytes.insert(bytes.end(), chunk, chunk + n);
    std::fclose(fp);
    return bytes;
}

// Cut the file short, then put its bytes back from `from` on, in place (same
// inode, so the handle CFITSIO holds sees both; bytes before `from` that a
// write changed stay changed).
bool cut(const std::string& path, long length) { return truncate(path.c_str(), length) == 0; }

bool restore(const std::string& path, const std::vector<char>& bytes, long from = 0) {
    FILE* fp = std::fopen(path.c_str(), "r+b");
    if (!fp) return false;
    const size_t n = bytes.size() - static_cast<size_t>(from);
    const bool ok = std::fseek(fp, from, SEEK_SET) == 0 && std::fwrite(bytes.data() + from, 1, n, fp) == n;
    return std::fclose(fp) == 0 && ok;
}

// The bytes [first, first + n) of the data unit must be pattern(first + k).
void expect_pattern(const std::string& what, const unsigned char* got, long first, long n) {
    for (long k = 0; k < n; ++k) {
        if (got[k] != pattern(first + k)) {
            fail(what + ": data byte " + std::to_string(first + k) + " is wrong", 0);
            return;
        }
    }
}

// Writes whose bytes must be in the data unit, and writes whose bytes may
// be (those before the record a failed write stopped at); every other byte
// must still be the pattern.
using Runs = std::vector<std::pair<long, std::vector<unsigned char>>>;

void expect_data_unit(const std::string& what, const std::string& path, const Runs& must, const Runs& may) {
    std::vector<unsigned char> got(kDataBytes);
    fitsfile* f = nullptr;
    int st = 0, anynul = 0;
    fits_open_diskfile(&f, path.c_str(), READONLY, &st);
    fits_read_img(f, TBYTE, 1, kDataBytes, nullptr, got.data(), &anynul, &st);
    fits_close_file(f, &st);
    if (st) {
        fail(what + ": read back", st);
        return;
    }
    std::vector<int> want(kDataBytes), alt(kDataBytes, -1);
    for (long i = 0; i < kDataBytes; ++i) want[i] = pattern(i);
    for (const auto& [first, bytes] : may)
        for (size_t k = 0; k < bytes.size(); ++k) alt[first + k] = bytes[k];
    for (const auto& [first, bytes] : must)
        for (size_t k = 0; k < bytes.size(); ++k) want[first + k] = bytes[k];
    long wrong = 0, first_wrong = -1;
    for (long i = 0; i < kDataBytes; ++i) {
        if (got[i] != want[i] && got[i] != alt[i]) {
            if (first_wrong < 0) first_wrong = i;
            wrong++;
        }
    }
    if (wrong)
        fail(what + ": " + std::to_string(wrong) + " data bytes wrong, the first at " +
                 std::to_string(first_wrong),
             0);
}

// ---- reads (a read-only file) ---------------------------------------------

// A record load fails on a file cut short behind the handle; the file is put
// back and the status cleared. A read that continues without a move reads
// the bytes after the last good read.
void read_after_a_failed_load(const std::string& dir, bool groups) {
    const std::string path = dir + (groups ? "/load-groups.fits" : "/load.fits");
    const long ds = write_fixture(path);
    if (ds < 0) return;
    const std::vector<char> bytes = file_bytes(path);
    fitsfile* f = nullptr;
    int st = 0;
    unsigned char got[64];
    fits_open_diskfile(&f, path.c_str(), READONLY, &st);
    ffmbyt(f, ds + 100, kReportEof, &st);
    ffgbyt(f, 50, got, &st);
    if (st) fail("first read", st);
    expect_pattern("first read", got, 100, 50);

    if (!cut(path, ds + 5 * kRecord + 100)) fail("cut " + path, 0);
    ffmbyt(f, ds + 6 * kRecord + 10, kReportEof, &st);
    if (st <= 0) fail("a move to a record past the cut succeeded", st);
    st = 0;
    fits_clear_errmsg();
    if (!restore(path, bytes)) fail("restore " + path, 0);

    std::memset(got, 0, sizeof got);
    if (groups) {
        ffgbytoff(f, 10, 3, 20, got, &st);
        if (st) fail("ffgbytoff after the failed load", st);
        expect_pattern("ffgbytoff group 1", got, 150, 10);
        expect_pattern("ffgbytoff group 2", got + 10, 180, 10);
        expect_pattern("ffgbytoff group 3", got + 20, 210, 10);
    } else {
        ffgbyt(f, 50, got, &st);
        if (st) fail("ffgbyt after the failed load", st);
        expect_pattern("ffgbyt after the failed load", got, 150, 50);
    }
    fits_close_file(f, &st);
}

// fits_flush_buffer(f, 1) while the position is in a record the file no
// longer has: the next read fails instead of copying, and once the file is
// back it reads that record.
void read_after_a_buffer_flush(const std::string& dir) {
    const std::string path = dir + "/flush-read.fits";
    const long ds = write_fixture(path);
    if (ds < 0) return;
    const std::vector<char> bytes = file_bytes(path);
    fitsfile* f = nullptr;
    int st = 0;
    unsigned char got[64];
    const long at = 6 * kRecord + 100;
    fits_open_diskfile(&f, path.c_str(), READONLY, &st);
    ffmbyt(f, ds + at, kReportEof, &st);
    ffgbyt(f, 50, got, &st);
    if (st) fail("first read", st);
    expect_pattern("first read", got, at, 50);

    if (!cut(path, ds + 5 * kRecord + 100)) fail("cut " + path, 0);
    // The system flush of a read-only stream can fail (EBADF on macOS); the
    // buffers are cleared before it.
    fits_flush_buffer(f, 1, &st);
    st = 0;
    fits_clear_errmsg();
    ffgbyt(f, 50, got, &st);
    if (st <= 0) fail("ffgbyt of a record past the cut succeeded", st);
    st = 0;
    fits_clear_errmsg();
    if (!restore(path, bytes)) fail("restore " + path, 0);

    std::memset(got, 0, sizeof got);
    ffgbyt(f, 50, got, &st);
    if (st) fail("ffgbyt once the file is back", st);
    expect_pattern("ffgbyt once the file is back", got, at + 50, 50);
    fits_close_file(f, &st);
}

// ---- writes after fits_flush_buffer(f, 1) ----------------------------------

enum class Write { bytes, long_bytes, groups };

// The bytes land at the file position and nowhere else.
void write_after_a_buffer_flush(const std::string& dir, Write how) {
    const std::string path = dir + "/flush-write-" + std::to_string(static_cast<int>(how)) + ".fits";
    const long ds = write_fixture(path);
    if (ds < 0) return;
    // ffpbyt writes a run of MINDIRECT (8640) bytes or more past the buffers.
    const long n = how == Write::long_bytes ? 4 * kRecord + 100 : how == Write::groups ? 30 : 50;
    std::vector<unsigned char> data = mine(100, n);
    fitsfile* f = nullptr;
    int st = 0;
    fits_open_diskfile(&f, path.c_str(), READWRITE, &st);
    ffmbyt(f, ds + 100, kReportEof, &st);
    fits_flush_buffer(f, 1, &st);
    if (st) fail("fits_flush_buffer", st);
    if (how == Write::groups)
        ffpbytoff(f, 10, 3, 20, data.data(), &st);
    else
        ffpbyt(f, n, data.data(), &st);
    if (st) fail("write after fits_flush_buffer", st);
    fits_close_file(f, &st);
    if (st) fail("close after the write", st);

    Runs must;
    if (how == Write::groups) {
        for (long g = 0; g < 3; ++g)
            must.push_back({100 + 30 * g, std::vector<unsigned char>(&data[10 * g], &data[10 * g] + 10)});
    } else {
        must.push_back({100, data});
    }
    expect_data_unit("the data unit after the write", path, must, {});
}

// ---- writes into a record that does not load (a file open for writing) -----

// The file is cut inside data record 5 (the sixth record of the file): data
// bytes from 5 * kRecord + 100 on are gone until the file is put back.
constexpr long kCutData = 5 * kRecord + 100;

// A write whose record fails to load fails; once the file is back, the
// write is retried. Only its bytes change.
void write_retried_after_a_failed_load(const std::string& dir) {
    const std::string path = dir + "/retry-write.fits";
    const long ds = write_fixture(path);
    if (ds < 0) return;
    const std::vector<char> bytes = file_bytes(path);
    const long at = 6 * kRecord + 10;
    std::vector<unsigned char> data = mine(at, 10);
    fitsfile* f = nullptr;
    int st = 0;
    fits_open_diskfile(&f, path.c_str(), READWRITE, &st);
    if (!cut(path, ds + kCutData)) fail("cut " + path, 0);
    fits_write_img(f, TBYTE, at + 1, 10, data.data(), &st);
    if (st <= 0) fail("a write into a record past the cut succeeded", st);
    st = 0;
    fits_clear_errmsg();
    if (!restore(path, bytes)) fail("restore " + path, 0);
    fits_write_img(f, TBYTE, at + 1, 10, data.data(), &st);
    if (st) fail("the retried write", st);
    fits_close_file(f, &st);
    if (st) fail("close", st);
    expect_data_unit("the data unit after the retried write", path, {{at, data}}, {});
}

// A write that runs into a record that fails to load fails there; the file
// is put back and the handle closed. The bytes before that record may have
// landed; the record itself does not change.
enum class Into { buffered, direct, groups };

void write_into_a_failed_load(const std::string& dir, Into how) {
    const std::string path = dir + "/into-" + std::to_string(static_cast<int>(how)) + ".fits";
    const long ds = write_fixture(path);
    if (ds < 0) return;
    const std::vector<char> bytes = file_bytes(path);
    fitsfile* f = nullptr;
    int st = 0;
    Runs may;
    fits_open_diskfile(&f, path.c_str(), READWRITE, &st);
    if (how == Into::direct) {
        // 4 * kRecord + 100 bytes from data byte 100: through the buffer to
        // the end of the first record, whole records straight to the file,
        // then the last record (data record 4) is read in to take the rest.
        // The file is cut inside that record.
        const long n = 4 * kRecord + 100;
        std::vector<unsigned char> data = mine(100, n);
        if (!cut(path, ds + 4 * kRecord + 100)) fail("cut " + path, 0);
        fits_write_img(f, TBYTE, 100 + 1, n, data.data(), &st);
        if (st <= 0) fail("a write into a record past the cut succeeded", st);
        may.push_back({100, std::vector<unsigned char>(data.begin(), data.begin() + (4 * kRecord - 100))});
        st = 0;
        fits_clear_errmsg();
        if (!restore(path, bytes, ds + 4 * kRecord + 100)) fail("restore " + path, 0);
    } else {
        if (!cut(path, ds + kCutData)) fail("cut " + path, 0);
        const long at = 5 * kRecord - 15;  // the last 15 bytes of data record 4
        if (how == Into::buffered) {
            std::vector<unsigned char> data = mine(at, 30);
            fits_write_img(f, TBYTE, at + 1, 30, data.data(), &st);
            may.push_back({at, std::vector<unsigned char>(data.begin(), data.begin() + 15)});
        } else {
            // Groups of 10 bytes, 20 apart: the first ends in data record
            // 4, the next two are in data record 5.
            std::vector<unsigned char> data = mine(at, 30);
            ffmbyt(f, ds + at, kIgnoreEof, &st);
            ffpbytoff(f, 10, 3, 20, data.data(), &st);
            may.push_back({at, std::vector<unsigned char>(data.begin(), data.begin() + 10)});
        }
        if (st <= 0) fail("a write into a record past the cut succeeded", st);
        st = 0;
        fits_clear_errmsg();
        if (!restore(path, bytes, ds + kCutData)) fail("restore " + path, 0);
    }
    fits_close_file(f, &st);
    if (st) fail("close", st);
    expect_data_unit("the data unit after the failed write", path, {}, may);
}

// A long write that fails partway: the file size limit is set inside the
// whole records it writes straight to the file, then lifted, and the handle
// closed. ffpbyt went on to read its last record from wherever the failed
// write left the file, and wrote that over the record.
void a_long_write_that_fails_partway(const std::string& dir) {
    const std::string path = dir + "/limit.fits";
    const long ds = write_fixture(path);
    if (ds < 0) return;
    const long n = 4 * kRecord + 100;
    std::vector<unsigned char> data = mine(100, n);
    fitsfile* f = nullptr;
    int st = 0, closed = 0;
    fits_open_diskfile(&f, path.c_str(), READWRITE, &st);
    ffmbyt(f, ds + 100, kReportEof, &st);
    std::signal(SIGXFSZ, SIG_IGN);
    struct rlimit old {};
    getrlimit(RLIMIT_FSIZE, &old);
    struct rlimit limit = old;
    limit.rlim_cur = static_cast<rlim_t>(ds + 2 * kRecord + 100);
    if (setrlimit(RLIMIT_FSIZE, &limit) != 0) {
        fail("setrlimit", 0);
        return;
    }
    ffpbyt(f, n, data.data(), &st);
    setrlimit(RLIMIT_FSIZE, &old);
    if (st <= 0) fail("a write past the file size limit succeeded", st);
    fits_clear_errmsg();
    fits_close_file(f, &closed);
    expect_data_unit("the data unit after the failed write", path, {}, {{100, data}});
}

// A flush that fails partway -- a file size limit inside the first of two
// records the handle modified -- then, once the limit is lifted, a write to
// the record after them. The record whose write failed was counted as
// written, so the next write and read did not seek: the second record's
// write went where the first's began, and the write after the flush read its
// record from wherever the failed writes left the file, then wrote that over
// the record.
void a_write_after_a_failed_flush(const std::string& dir) {
    const std::string path = dir + "/flush-fail.fits";
    const long ds = write_fixture(path);
    if (ds < 0) return;
    const long first = 3 * kRecord;  // data records 3 and 4, through the buffers
    std::vector<unsigned char> modified = mine(first, 2 * kRecord);
    const long at = 5 * kRecord;  // the start of data record 5
    std::vector<unsigned char> after = mine(at, 11);
    fitsfile* f = nullptr;
    int st = 0, closed = 0;
    fits_open_diskfile(&f, path.c_str(), READWRITE, &st);
    fits_write_img(f, TBYTE, first + 1, 2 * kRecord, modified.data(), &st);
    if (st) {
        fail("write data records 3 and 4", st);
        return;
    }
    std::signal(SIGXFSZ, SIG_IGN);
    struct rlimit old {};
    getrlimit(RLIMIT_FSIZE, &old);
    struct rlimit limit = old;
    limit.rlim_cur = static_cast<rlim_t>(ds + first + 100);
    if (setrlimit(RLIMIT_FSIZE, &limit) != 0) {
        fail("setrlimit", 0);
        return;
    }
    fits_flush_buffer(f, 0, &st);
    setrlimit(RLIMIT_FSIZE, &old);
    if (st <= 0) fail("a flush past the file size limit succeeded", st);
    st = 0;
    fits_clear_errmsg();
    fits_write_img(f, TBYTE, at + 1, 11, after.data(), &st);
    fits_close_file(f, &closed);
    if (st || closed) fail("the write after the failed flush", st ? st : closed);
    expect_data_unit("the data unit after the failed flush", path, {{at, after}}, {{first, modified}});
}

// ---- files that end inside a record (open for writing) ----------------------

long file_size(const std::string& path) { return static_cast<long>(file_bytes(path).size()); }

// The primary data unit must read back as pattern(i) for its first n bytes.
void expect_primary(const std::string& what, const std::string& path, long n) {
    std::vector<unsigned char> got(n);
    fitsfile* f = nullptr;
    int st = 0, anynul = 0;
    fits_open_diskfile(&f, path.c_str(), READONLY, &st);
    fits_read_img(f, TBYTE, 1, n, nullptr, got.data(), &anynul, &st);
    if (f) {
        int closed = 0;
        fits_close_file(f, &closed);
    }
    if (st) {
        fail(what + ": read back", st);
        return;
    }
    expect_pattern(what, got.data(), 0, n);
}

// A file whose data unit stops at the end of its data, or inside its fill,
// opened for writing to edit a keyword: the close pads the last record with
// its fill, as CFITSIO always did. Once a failed load left its buffer
// holding no record, the close failed with READ_ERROR.
void edit_a_file_cut_short_of_its_fill(const std::string& dir, long past_data) {
    const std::string path = dir + "/cut-fill.fits";
    const long n = 19 * kRecord + 100;  // 100 data bytes in the last record
    const long ds = write_fixture(path, n);
    if (ds < 0 || !cut(path, ds + n + past_data)) return;
    fitsfile* f = nullptr;
    int st = 0, closed = 0;
    fits_open_diskfile(&f, path.c_str(), READWRITE, &st);
    fits_update_key_lng(f, "EDITED", 1, "", &st);
    fits_close_file(f, &closed);
    if (st || closed) fail("the edit and close", st ? st : closed);
    if (file_size(path) != ds + 20 * kRecord) fail("the last record was not padded", 0);
    expect_primary("the data unit after the edit", path, n);
}

// A file with a stray end-of-file byte after its last record, whose header
// grows by a block: ffiblk moves every block down and writes the last over
// the stray byte's record. Once a failed load left its buffer holding no
// record, that write failed and the block it carried was lost.
void grow_a_header_over_a_stray_byte(const std::string& dir) {
    const std::string path = dir + "/stray-grow.fits";
    if (write_fixture(path) < 0) return;
    if (FILE* fp = std::fopen(path.c_str(), "ab")) {
        std::fputc('\n', fp);
        std::fclose(fp);
    }
    fitsfile* f = nullptr;
    int st = 0, closed = 0;
    fits_open_diskfile(&f, path.c_str(), READWRITE, &st);
    for (int k = 0; k < 40 && st == 0; ++k)
        fits_write_key_lng(f, ("KEY" + std::to_string(k)).c_str(), k, "", &st);
    fits_close_file(f, &closed);
    if (st || closed) fail("the header growth and close", st ? st : closed);
    expect_primary("the data unit after the header grew", path, kDataBytes);
}

// An HDU appended to a file whose last data unit has no fill, or that ends
// with stray bytes after its last record (as some editors add). CFITSIO
// wrote the new records on from the end of the file, out of place, or
// failed to read back the header it wrote over the stray bytes.
void append_after(const std::string& dir, const char* tail, bool cut_fill) {
    const std::string path = dir + "/append.fits";
    const long n = cut_fill ? 100 : kDataBytes;
    const long ds = write_fixture(path, n);
    if (ds < 0 || (cut_fill && !cut(path, ds + n))) return;
    if (*tail) {
        if (FILE* fp = std::fopen(path.c_str(), "ab")) {
            std::fputs(tail, fp);
            std::fclose(fp);
        }
    }
    long naxes[1] = {100};
    std::vector<unsigned char> data = mine(0, 100);
    fitsfile* f = nullptr;
    int st = 0, closed = 0;
    fits_open_diskfile(&f, path.c_str(), READWRITE, &st);
    fits_create_img(f, BYTE_IMG, 1, naxes, &st);
    fits_write_img(f, TBYTE, 1, 100, data.data(), &st);
    fits_close_file(f, &closed);
    if (st || closed) {
        fail("the append and close", st ? st : closed);
        return;
    }
    expect_primary("the first HDU after the append", path, n);
    std::vector<unsigned char> got(100);
    int anynul = 0, nhdus = 0;
    st = 0;
    fits_open_diskfile(&f, path.c_str(), READONLY, &st);
    fits_get_num_hdus(f, &nhdus, &st);
    fits_movabs_hdu(f, 2, nullptr, &st);
    fits_read_img(f, TBYTE, 1, 100, nullptr, got.data(), &anynul, &st);
    if (f) {
        int c = 0;
        fits_close_file(f, &c);
    }
    if (st || nhdus != 2 || got != data) fail("the appended HDU does not read back", st);
}

// A data unit cut inside its data, open for writing. A read of the missing
// bytes fails, as on a read-only file. The header cannot grow: ffiblk would
// have to move the record the file is cut in, which does not read; it moved
// the data unit's address anyway, and the close wrote the end of the header
// over the data (the single-block move also moved the blocks before the cut
// one, and lost the last). The key that does not fit fails; the data that is
// there must read back, and the file must open.
void grow_a_header_over_a_cut_data_unit(const std::string& dir, long cut_record) {
    const std::string path = dir + "/cut-data.fits";
    const long ds = write_fixture(path);
    const long present = cut_record * kRecord + 100;
    if (ds < 0 || !cut(path, ds + present)) return;
    fitsfile* f = nullptr;
    int st = 0, closed = 0;
    std::vector<unsigned char> got(kDataBytes);
    int anynul = 0;
    fits_open_diskfile(&f, path.c_str(), READWRITE, &st);
    fits_read_img(f, TBYTE, 1, kDataBytes, nullptr, got.data(), &anynul, &st);
    if (st != READ_ERROR) fail("a read of the missing data, open for writing", st);
    st = 0;
    fits_clear_errmsg();
    int k = 0;
    for (; k < 40 && st == 0; ++k)
        fits_write_key_lng(f, ("KEY" + std::to_string(k)).c_str(), k, "", &st);
    if (st == 0) fail("the header grew over the cut record", 0);
    fits_close_file(f, &closed);
    fits_clear_errmsg();
    expect_primary("the data unit after the header could not grow", path, present);
}

struct Case {
    const char* name;
    void (*run)(const std::string&);
};

const Case kCases[] = {
    {"ffgbyt after a failed load", [](const std::string& d) { read_after_a_failed_load(d, false); }},
    {"ffgbytoff after a failed load", [](const std::string& d) { read_after_a_failed_load(d, true); }},
    {"ffgbyt after fits_flush_buffer(f, 1)", [](const std::string& d) { read_after_a_buffer_flush(d); }},
    {"ffpbyt after fits_flush_buffer(f, 1)",
     [](const std::string& d) { write_after_a_buffer_flush(d, Write::bytes); }},
    {"ffpbyt (direct) after fits_flush_buffer(f, 1)",
     [](const std::string& d) { write_after_a_buffer_flush(d, Write::long_bytes); }},
    {"ffpbytoff after fits_flush_buffer(f, 1)",
     [](const std::string& d) { write_after_a_buffer_flush(d, Write::groups); }},
    {"a write retried after its record failed to load",
     [](const std::string& d) { write_retried_after_a_failed_load(d); }},
    {"a write into a record that fails to load",
     [](const std::string& d) { write_into_a_failed_load(d, Into::buffered); }},
    {"a long (direct) write into a record that fails to load",
     [](const std::string& d) { write_into_a_failed_load(d, Into::direct); }},
    {"ffpbytoff into a record that fails to load",
     [](const std::string& d) { write_into_a_failed_load(d, Into::groups); }},
    {"a long (direct) write that fails partway",
     [](const std::string& d) { a_long_write_that_fails_partway(d); }},
    {"a write after a flush that failed partway",
     [](const std::string& d) { a_write_after_a_failed_flush(d); }},
    {"an edit of a file cut at the end of its data",
     [](const std::string& d) { edit_a_file_cut_short_of_its_fill(d, 0); }},
    {"an edit of a file cut inside its fill",
     [](const std::string& d) { edit_a_file_cut_short_of_its_fill(d, 50); }},
    {"a header that grows over a stray end-of-file byte",
     [](const std::string& d) { grow_a_header_over_a_stray_byte(d); }},
    {"an HDU appended after a stray end-of-file byte",
     [](const std::string& d) { append_after(d, "\n", false); }},
    {"an HDU appended after two stray bytes", [](const std::string& d) { append_after(d, "\n\n", false); }},
    {"an HDU appended after a data unit without its fill",
     [](const std::string& d) { append_after(d, "", true); }},
    {"a header that cannot grow over its data unit cut in its first record",
     [](const std::string& d) { grow_a_header_over_a_cut_data_unit(d, 0); }},
    {"a header that cannot grow over its data unit cut in its sixth record",
     [](const std::string& d) { grow_a_header_over_a_cut_data_unit(d, 5); }},
};

}  // namespace

int main(int argc, char** argv) {
    std::string dir;
    if (argc > 1) {
        dir = argv[1];
    } else {
        char tmpl[] = "/tmp/torchfits-cfitsio-record-buffers.XXXXXX";
        if (mkdtemp(tmpl) == nullptr) return 2;
        dir = tmpl;
    }
    int failed = 0;
    for (const Case& c : kCases) {
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) return 2;
        if (child == 0) {
            c.run(dir);
            std::fflush(nullptr);
            _exit(failures ? 1 : 0);
        }
        int wstatus = 0;
        if (waitpid(child, &wstatus, 0) != child) return 2;
        if (WIFSIGNALED(wstatus)) {
            std::printf("FAIL %s: crashed (signal %d)\n", c.name, WTERMSIG(wstatus));
            failed++;
        } else if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
            std::printf("FAIL %s\n", c.name);
            failed++;
        } else {
            std::printf("ok   %s\n", c.name);
        }
    }
    std::printf("cases=%zu failures=%d\n", sizeof kCases / sizeof kCases[0], failed);
    if (failed == 0) std::printf("all checks passed\n");
    return failed ? 1 : 0;
}
