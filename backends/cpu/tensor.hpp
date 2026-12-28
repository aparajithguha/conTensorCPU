// Phase 1 tensor work: correctness checks and ggml baseline benchmarks.
#pragma once
#include <cstdint>

#include "core/json.hpp"
#include "core/util.hpp"
#include "ggml.h"

namespace ate {

// Fingerprint of synthetic_f32(4096, 1234), equal on every supported platform.
constexpr uint64_t kSyntheticFingerprint = 0x206bfce1d2e56b11ULL;

struct MoeGraph {
  ggml_tensor* out;  // [hidden, tokens]
  ggml_tensor* ids;  // [k, tokens], the experts chosen
};

// Router, top-k selection, expert matrices and weighted sum, built the way
// llama.cpp builds it. x is [hidden, tokens]; up, gate are [hidden, inter,
// experts]; down is [inter, hidden, experts]; gate may be null.
MoeGraph build_moe(ggml_context* ctx, ggml_tensor* x, ggml_tensor* router, ggml_tensor* gate, ggml_tensor* up,
                   ggml_tensor* down, int k, ggml_unary_op act);

// Both append result rows as they go. See benchmarks/bench.hpp.
void validate(const Options& opt, Json& rows);
void bench_tensor(const Options& opt, Json& rows);

}  // namespace ate
