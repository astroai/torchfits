// CFITSIO's cache of decompressed tiles.
//
// imcomp_decompress_tile() keeps the last tiles for the next read of the same
// pixels. It looked only at the row and the data type, so a read with another
// null value or another scaling returned the pixels of the read before it, and
// one with null flags after one without read them through a null pointer
// (extern/patches/cfitsio-4.8.0-ztiles-cached). torchfits opens the file
// again for such reads; other users of the core library may not. Measured:
// with CFITSIO 4.8.0 both null values and the scaling are ignored, and the first
// read of null flags crashes.
#include <cstdio>
#include <string>
#include <vector>
#include <fitsio.h>

namespace {

constexpr long kSide = 8;
constexpr long kPixels = kSide * kSide;
int failures = 0;

void check(const char* what, double got, double expected) {
    if (got == expected) return;
    std::printf("FAIL %s: %g, expected %g\n", what, got, expected);
    failures++;
}

// Pixels 0, 1, 2, ... in tiles of 4 x 4; pixel 5 is undefined when there is a BLANK.
fitsfile* image(const std::string& path, bool blank, int* status) {
    fitsfile* f = nullptr;
    long axes[2] = {kSide, kSide};
    long tile[2] = {4, 4};
    std::vector<short> pixels(kPixels);
    for (long i = 0; i < kPixels; i++) pixels[i] = static_cast<short>(i);
    fits_create_file(&f, ("!" + path).c_str(), status);
    fits_set_compression_type(f, RICE_1, status);
    fits_set_tile_dim(f, 2, tile, status);
    fits_create_img(f, SHORT_IMG, 2, axes, status);
    short five = 5;
    if (blank) fits_write_key(f, TSHORT, "BLANK", &five, nullptr, status);
    fits_write_img(f, TSHORT, 1, kPixels, pixels.data(), status);
    fits_close_file(f, status);
    fits_open_file(&f, path.c_str(), READONLY, status);
    fits_movabs_hdu(f, 2, nullptr, status);
    return f;
}

short pixel(fitsfile* f, int index, short* null_value, int* status) {
    short out[2 * kSide];
    fits_read_img(f, TSHORT, 1, 2 * kSide, null_value, out, nullptr, status);
    return out[index];
}

void flags(fitsfile* f, const char* what, char expected, int* status) {
    short out[2 * kSide];
    char undefined[2 * kSide];
    fits_read_imgnull(f, TSHORT, 1, 2 * kSide, out, undefined, nullptr, status);
    check(what, undefined[5], expected);
    check(what, undefined[4], 0);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp";
    int status = 0;
    short hundred = 100;
    short two_hundred = 200;

    fitsfile* f = image(dir + "/blank.fits", true, &status);
    check("as stored", pixel(f, 5, nullptr, &status), 5);
    check("null value 100", pixel(f, 5, &hundred, &status), 100);
    check("null value 200", pixel(f, 5, &two_hundred, &status), 200);
    check("as stored again", pixel(f, 5, nullptr, &status), 5);
    fits_set_bscale(f, 10.0, 1.0, &status);
    check("scaled", pixel(f, 4, nullptr, &status), 41);
    fits_set_bscale(f, 1.0, 0.0, &status);
    check("not scaled", pixel(f, 4, nullptr, &status), 4);
    std::fflush(nullptr);
    flags(f, "null flags", 1, &status);
    flags(f, "null flags from the cache", 1, &status);
    fits_close_file(f, &status);

    f = image(dir + "/plain.fits", false, &status);
    flags(f, "null flags without BLANK", 0, &status);
    flags(f, "null flags without BLANK from the cache", 0, &status);
    fits_close_file(f, &status);

    check("status", status, 0);
    if (failures == 0) std::printf("all checks passed\n");
    return failures ? 1 : 0;
}
