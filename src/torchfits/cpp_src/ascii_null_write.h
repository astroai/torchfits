#pragma once

// Null fields of an ASCII table (XTENSION = 'TABLE') on write.
//
// An ASCII table stores every value as text, so it has no NaN: a null field
// holds its column's TNULLn text. The Python layer hands every native writer
// of ASCII rows a null cell of a numeric column as a NaN in a floating-point
// payload (it turns Arrow nulls, masked elements and the null values the
// readers return into NaN: _io_engine/_write_helpers.py,
// _ascii_null_cells). The writers write the column's values with each NaN
// replaced by 0 (ascii_payload_nulls), then that field again as the null
// text (write_ascii_null_fields). CFITSIO would format a NaN as "nan", which
// no FITS reader parses, and its own null writer (ffpclu) keeps only the
// first 17 characters of TNULLn.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <fitsio.h>

namespace torchfits {

// The field a null of ASCII-table column `colnum` is written as: its TNULLn
// value as CFITSIO reads it (quotes and trailing blanks dropped, leading
// blanks kept, which CFITSIO compares too), left-justified and blank-padded
// to the field width -- the field torchfits, CFITSIO and astropy all read as
// null. Throws std::invalid_argument (ValueError) when the column has no
// TNULLn or its text does not fit the field.
inline std::string ascii_null_field(fitsfile* fptr, int colnum, const std::string& column) {
    char keyname[FLEN_KEYWORD] = {0};
    char value[FLEN_VALUE] = {0};
    int st = 0;
    fits_make_keyn("TNULL", colnum, keyname, &st);
    fits_read_key(fptr, TSTRING, keyname, value, nullptr, &st);
    if (st != 0) {
        fits_clear_errmsg();
        throw std::invalid_argument(
            "column '" + column + "' has null values, which an ASCII table stores "
            "as the column's TNULLn text, and the column has no TNULLn; give it "
            "one (torchfits.update_header(path, {'" + std::string(keyname) +
            "': 'NULL'}, hdu=...)) or use a binary table");
    }
    std::string text(value);
    while (!text.empty() && text.back() == ' ') text.pop_back();
    int typecode = 0;
    long repeat = 0;
    long width = 0;
    fits_get_coltype(fptr, colnum, &typecode, &repeat, &width, &st);
    if (st != 0) {
        fits_clear_errmsg();
        throw std::runtime_error("Failed to get the field width of column '" + column + "'");
    }
    if (static_cast<long>(text.size()) > width) {
        throw std::invalid_argument(
            "column '" + column + "': its TNULLn '" + text + "' (" +
            std::to_string(text.size()) + " characters) does not fit its " +
            std::to_string(width) +
            "-character field, so a null cannot be written; give the column a "
            "shorter TNULLn");
    }
    text.resize(static_cast<size_t>(width), ' ');
    return text;
}

// The null cells of an ASCII-table column's floating-point payload: appends
// first_row + i to `rows` for each NaN element i (a column of an ASCII table
// holds one element per row) and returns the payload to write in its place,
// a copy in `copy` with 0 where the NaN were, or `data` when there is none.
// An infinity has no field it reads back as: std::invalid_argument.
inline const void* ascii_payload_nulls(const void* data, int datatype, long n, LONGLONG first_row,
                                       const std::string& column, std::vector<LONGLONG>& rows,
                                       std::vector<uint8_t>& copy) {
    if (datatype != TDOUBLE && datatype != TFLOAT) return data;
    const size_t esize = datatype == TDOUBLE ? sizeof(double) : sizeof(float);
    const auto value = [&](long i) -> double {
        if (datatype == TDOUBLE) return static_cast<const double*>(data)[i];
        return static_cast<double>(static_cast<const float*>(data)[i]);
    };
    bool any = false;
    for (long i = 0; i < n; ++i) {
        const double v = value(i);
        if (std::isinf(v)) {
            throw std::invalid_argument(
                "column '" + column + "': an ASCII table cannot store infinite values "
                "(no field reads back as one); write a binary table instead");
        }
        if (std::isnan(v)) {
            rows.push_back(first_row + i);
            any = true;
        }
    }
    if (!any) return data;
    copy.assign(static_cast<const uint8_t*>(data),
                static_cast<const uint8_t*>(data) + static_cast<size_t>(n) * esize);
    for (LONGLONG row : rows) {
        const size_t i = static_cast<size_t>(row - first_row);
        if (datatype == TDOUBLE) {
            const double zero = 0.0;
            std::memcpy(copy.data() + i * esize, &zero, esize);
        } else {
            const float zero = 0.0f;
            std::memcpy(copy.data() + i * esize, &zero, esize);
        }
    }
    return copy.data();
}

// Writes `field` (ascii_null_field) over column `colnum` in each of `rows`
// (1-based row numbers of the open ASCII-table HDU).
inline void write_ascii_null_fields(fitsfile* fptr, int colnum, const std::vector<LONGLONG>& rows,
                                    const std::string& field, int* status) {
    if (*status != 0 || rows.empty()) return;
    char ttype[FLEN_VALUE] = {0};
    char tunit[FLEN_VALUE] = {0};
    char tform[FLEN_VALUE] = {0};
    char nulstr[FLEN_VALUE] = {0};
    char tdisp[FLEN_VALUE] = {0};
    long tbcol = 0;
    double scale = 1.0;
    double zero = 0.0;
    fits_get_acolparms(fptr, colnum, ttype, &tbcol, tunit, tform, &scale, &zero, nulstr, tdisp,
                       status);
    if (*status != 0) return;
    auto* bytes = reinterpret_cast<unsigned char*>(const_cast<char*>(field.data()));
    for (LONGLONG row : rows) {
        fits_write_tblbytes(fptr, row, tbcol, static_cast<LONGLONG>(field.size()), bytes, status);
        if (*status != 0) return;
    }
}

}  // namespace torchfits
