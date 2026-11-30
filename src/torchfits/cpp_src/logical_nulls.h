#pragma once

// Logical nulls at the table writers' binding boundary.
//
// A boolean column with nulls arrives from Python as its plain values (a
// bool array, False at a null) plus a separate mapping {column: bool null
// mask} -- the writers' `logical_nulls` argument. The packers downstream
// read one byte per element: 0 (F), 1 (T) or table_pack::kLogicalNull (the
// FITS null, byte 0 on disk). fold_logical_nulls() makes those bytes in a
// buffer of its own, in the mapping the binding hands to the packers -- a
// local of the C++ call that Python code never sees, so no array Python
// works with holds a byte that is not a valid bool.

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "table_pack.h"

namespace torchfits {

namespace nb = nanobind;

namespace logical_nulls_detail {

using HostArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;

inline HostArray bool_array(nb::handle value, const std::string& column, const char* what) {
    HostArray arr;
    if (!nb::try_cast(value, arr)) {
        throw std::invalid_argument("column '" + column + "': the logical-null " + what +
                                    " must be a C-contiguous bool array");
    }
    const nb::dlpack::dtype dt = arr.dtype();
    if (dt.code != static_cast<uint8_t>(nb::dlpack::dtype_code::Bool) || dt.bits != 8) {
        throw std::invalid_argument("column '" + column + "': the logical-null " + what +
                                    " must be a bool array");
    }
    return arr;
}

}  // namespace logical_nulls_detail

// tensor_dict with each column named in `nulls` (a mapping, or None) replaced
// by its logical codes: 0 / 1 from the column's values, kLogicalNull where its
// mask is set. Column order is kept. A mask whose size differs from its
// column's, or one naming no column, is an invalid_argument (ValueError).
inline nb::dict fold_logical_nulls(nb::dict tensor_dict, nb::handle nulls) {
    if (!nulls.is_valid() || nulls.is_none()) return tensor_dict;
    nb::dict masks = nb::cast<nb::dict>(nulls);
    if (masks.size() == 0) return tensor_dict;
    for (auto item : masks) {
        if (!tensor_dict.contains(item.first)) {
            throw std::invalid_argument("logical_nulls names column '" +
                                        nb::cast<std::string>(nb::str(item.first)) +
                                        "', which the table does not have");
        }
    }
    nb::dict out;
    for (auto item : tensor_dict) {
        if (!masks.contains(item.first)) {
            out[item.first] = item.second;
            continue;
        }
        const std::string column = nb::cast<std::string>(nb::str(item.first));
        auto values = logical_nulls_detail::bool_array(item.second, column, "values");
        auto mask = logical_nulls_detail::bool_array(masks[item.first], column, "mask");
        if (values.size() != mask.size()) {
            throw std::invalid_argument("column '" + column + "': " +
                                        std::to_string(mask.size()) + " null flags for " +
                                        std::to_string(values.size()) + " values");
        }
        const size_t n = values.size();
        auto* codes = new uint8_t[n > 0 ? n : 1];
        // Read both as bytes (never through a C++ bool).
        const auto* v = static_cast<const uint8_t*>(values.data());
        const auto* m = static_cast<const uint8_t*>(mask.data());
        for (size_t i = 0; i < n; ++i) {
            codes[i] = m[i] ? table_pack::kLogicalNull : (v[i] ? 1 : 0);
        }
        nb::capsule owner(codes, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
        std::vector<size_t> shape(values.ndim());
        for (size_t d = 0; d < values.ndim(); ++d) shape[d] = values.shape(d);
        // A bool-typed view, so the writers lay the column out as logical;
        // they read its bytes as codes.
        out[item.first] = nb::ndarray<nb::numpy, bool>(codes, shape.size(), shape.data(), owner);
    }
    return out;
}

}  // namespace torchfits
