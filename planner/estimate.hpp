// `ate estimate`: cost model for one decoded token, from measured hardware
// rates and model shapes. Every number it produces is an estimate, not a
// measurement of token generation.
#pragma once
#include <string>

#include "core/json.hpp"
#include "core/util.hpp"

namespace ate {

// Appends rows to `rows`; returns the readable report.
std::string estimate(const Options& opt, Json& rows);

}  // namespace ate
