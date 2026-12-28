// Independent reference maths, written without ggml so that it can check ggml.
// Plain loops in double precision: slow and easy to read on purpose.
// Matrices are row-major: w[row * cols + col].
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ate::ref {

using Vec = std::vector<float>;

float half_to_float(uint16_t h);

// Decoders for ggml's block formats. n is the number of values.
Vec decode_f16(const uint8_t* data, size_t n);
Vec decode_q8_0(const uint8_t* data, size_t n);  // n multiple of 32
Vec decode_q4_0(const uint8_t* data, size_t n);  // n multiple of 32
Vec decode_q4_k(const uint8_t* data, size_t n);  // n multiple of 256
Vec decode_mxfp4(const uint8_t* data, size_t n);  // n multiple of 32; OCP MX format

// y[r * rows + i] = sum_j w[i][j] * x[r * cols + j], for each of n input rows.
Vec matmul(const Vec& w, size_t rows, size_t cols, const Vec& x, size_t n);

Vec rms_norm(const Vec& x, double eps);
Vec silu(const Vec& x);
Vec gelu(const Vec& x);  // tanh approximation, as used by ggml_gelu
Vec softmax(const Vec& x);

// Causal attention. q, k, v are positions x dim; returns positions x dim.
Vec causal_attention(const Vec& q, const Vec& k, const Vec& v, size_t positions, size_t dim);

// Rotary position encoding on adjacent pairs; x is positions x dim.
Vec rope(const Vec& x, size_t positions, size_t dim, double base);

// Rotary encoding of the first n_rot values of each row, pairing value j with
// value j + n_rot/2 (the layout Qwen and Gemma use); the rest pass through.
Vec rope_partial(const Vec& x, size_t positions, size_t dim, size_t n_rot, double base);

// Sparse attention for one new position: score every past position with a small
// index query and key, keep the `budget` best, attend over those only.
Vec indexed_attention(const Vec& q, const Vec& keys, const Vec& values, const Vec& index_q, const Vec& index_keys,
                      size_t positions, size_t dim, size_t index_dim, int budget);

// Indices of the k largest values, largest first.
std::vector<int> top_k(const Vec& x, int k);

// Gated delta-rule update of a recurrent state (value_dim x key_dim):
//   S' = g*S,  S'' = S' + beta * (v - S' k) k^T
Vec delta_update(const Vec& state, const Vec& key, const Vec& value, float g, float beta);

}  // namespace ate::ref
