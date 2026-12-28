#include "backends/cpu/gemv_bf16.hpp"

#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define ATE_GEMV_X86 1
#include <immintrin.h>
#define ATE_GEMV_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace ate {

#ifdef ATE_GEMV_X86
namespace {

inline float bf16_value(uint16_t h) {
  const uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// Eight BF16 values widened to F32: the 16 bits become the upper half of the float.
ATE_GEMV_AVX2 inline __m256 load8(const uint16_t * p) {
  return _mm256_castsi256_ps(
      _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))), 16));
}

// Four rows at once, so each piece of x is loaded once for all of them. Two sums per row keep
// eight independent additions in flight and each running sum short.
ATE_GEMV_AVX2 void rows4(const uint16_t * w, size_t stride, const float * x, float * y, int64_t n_col) {
  const uint16_t * r0 = w;
  const uint16_t * r1 = w + stride;
  const uint16_t * r2 = w + 2 * stride;
  const uint16_t * r3 = w + 3 * stride;
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  int64_t c = 0;
  for (; c + 16 <= n_col; c += 16) {
    const __m256 x0 = _mm256_loadu_ps(x + c), x1 = _mm256_loadu_ps(x + c + 8);
    a0 = _mm256_fmadd_ps(load8(r0 + c), x0, a0);
    b0 = _mm256_fmadd_ps(load8(r0 + c + 8), x1, b0);
    a1 = _mm256_fmadd_ps(load8(r1 + c), x0, a1);
    b1 = _mm256_fmadd_ps(load8(r1 + c + 8), x1, b1);
    a2 = _mm256_fmadd_ps(load8(r2 + c), x0, a2);
    b2 = _mm256_fmadd_ps(load8(r2 + c + 8), x1, b2);
    a3 = _mm256_fmadd_ps(load8(r3 + c), x0, a3);
    b3 = _mm256_fmadd_ps(load8(r3 + c + 8), x1, b3);
  }
  const __m256 s01 = _mm256_hadd_ps(_mm256_add_ps(a0, b0), _mm256_add_ps(a1, b1));
  const __m256 s23 = _mm256_hadd_ps(_mm256_add_ps(a2, b2), _mm256_add_ps(a3, b3));
  const __m256 s = _mm256_hadd_ps(s01, s23);
  float out[4];
  _mm_storeu_ps(out, _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)));
  for (; c < n_col; ++c) {
    out[0] += bf16_value(r0[c]) * x[c];
    out[1] += bf16_value(r1[c]) * x[c];
    out[2] += bf16_value(r2[c]) * x[c];
    out[3] += bf16_value(r3[c]) * x[c];
  }
  std::memcpy(y, out, sizeof(out));
}

ATE_GEMV_AVX2 void row1(const uint16_t * w, const float * x, float * y, int64_t n_col) {
  __m256 a = _mm256_setzero_ps(), b = a;
  int64_t c = 0;
  for (; c + 16 <= n_col; c += 16) {
    a = _mm256_fmadd_ps(load8(w + c), _mm256_loadu_ps(x + c), a);
    b = _mm256_fmadd_ps(load8(w + c + 8), _mm256_loadu_ps(x + c + 8), b);
  }
  const __m256 s = _mm256_add_ps(a, b);
  __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  q = _mm_add_ps(q, _mm_movehl_ps(q, q));
  q = _mm_add_ss(q, _mm_movehdup_ps(q));
  float out = _mm_cvtss_f32(q);
  for (; c < n_col; ++c) out += bf16_value(w[c]) * x[c];
  *y = out;
}

}  // namespace

bool gemv_bf16_supported() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }

ATE_GEMV_AVX2 void gemv_bf16(const uint16_t * w, size_t row_stride, const float * x, float * y, int64_t n_col,
                             int64_t begin, int64_t end) {
  int64_t r = begin;
  for (; r + 4 <= end; r += 4) rows4(w + r * row_stride, row_stride, x, y + r, n_col);
  for (; r < end; ++r) row1(w + r * row_stride, x, y + r, n_col);
}

#else

bool gemv_bf16_supported() { return false; }
void gemv_bf16(const uint16_t *, size_t, const float *, float *, int64_t, int64_t, int64_t) {}

#endif

}  // namespace ate
