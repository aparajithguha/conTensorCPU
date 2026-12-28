// Small compute kernels with a plain reference version of each.
// These are measurement probes, not ggml kernels and not the Q4_K format.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace ate {

enum class Backend { Portable, Avx2, Neon };

Backend resolve_backend(const std::string& name);  // "auto" picks the best available
const char* backend_name(Backend b);

// f32 multiply-add chains. flops_per_iter() * iters operations are performed.
// SIMD backends accumulate (v += mul * add), as matrix kernels do; the portable
// one uses v = v * mul + add so the compiler cannot lift the product out.
// Returns the sum of all chains so the work cannot be optimised away.
float fma_chains(Backend b, uint64_t iters, float mul, float add);
double fma_flops_per_iter(Backend b);
int fma_chain_count(Backend b);

// Dot product of int8 vectors with values in [-127, 127]; n is a multiple of 32.
int64_t dot_i8(Backend b, const int8_t* a, const int8_t* x, size_t n);
int64_t dot_i8_reference(const int8_t* a, const int8_t* x, size_t n);

// Matrix-vector probe with 4-bit weights (two per byte, value = nibble - 8).
// Each row is kQ4RowBytes of weights times the same int8 vector x of
// 2 * kQ4RowBytes values in [-127, 127]. Returns the sum of all row results.
constexpr size_t kQ4RowBytes = 2048;
int64_t q4_rows(Backend b, const uint8_t* w, const int8_t* x, size_t rows);
int64_t q4_rows_reference(const uint8_t* w, const int8_t* x, size_t rows);

// Sum of 64-bit words, used for the read bandwidth test. bytes is a multiple of 128.
uint64_t read_sum(Backend b, const uint8_t* p, size_t bytes);
// The same sum, asking for data ahead of use (AVX2 only; otherwise identical).
uint64_t read_sum_prefetch(Backend b, const uint8_t* p, size_t bytes);

}  // namespace ate
