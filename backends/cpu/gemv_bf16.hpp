// The "tensor engine": a BF16 matrix times one F32 vector, the math behind the large layers that every
// new token passes through (attention weights and the output table).
//
// Unlike ggml's path, the vector stays F32 (ggml rounds it to BF16 first), so results are a little
// closer to exact arithmetic and each element needs one conversion instead of two.
#pragma once
#include <cstddef>
#include <cstdint>

namespace ate {

// Whether this CPU can run the kernel (AVX2 and FMA).
bool gemv_bf16_supported();

// y[r] = sum over c < n_col of w[r * row_stride + c] * x[c], for rows r in [begin, end).
// w is BF16; row_stride is in elements.
void gemv_bf16(const uint16_t * w, size_t row_stride, const float * x, float * y, int64_t n_col, int64_t begin, int64_t end);

}  // namespace ate
