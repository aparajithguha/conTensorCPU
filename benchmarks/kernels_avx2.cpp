// AVX2 and FMA kernels. MSVC builds this file alone with /arch:AVX2 so that no
// legacy SSE instructions are mixed in; GCC and Clang use per-function targets.
// Called only after resolve_backend() has checked the CPU.
#include "benchmarks/kernels.hpp"
#include "benchmarks/kernels_internal.hpp"

#ifdef ATE_X86
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define ATE_AVX2 __attribute__((target("avx2,fma")))
#else
#define ATE_AVX2
#endif

namespace ate {

ATE_AVX2 float fma_avx2(uint64_t iters, float mul, float add) {
  const __m256 m = _mm256_set1_ps(mul), a = _mm256_set1_ps(add);
#define INIT(i) __m256 v##i = _mm256_set1_ps(static_cast<float>(i) * 0.01f);
  ATE_REP10(INIT)
#undef INIT
  for (uint64_t k = 0; k < iters; ++k) {
#define STEP(i) v##i = _mm256_fmadd_ps(m, a, v##i);
    ATE_REP10(STEP)
#undef STEP
  }
  __m256 s = _mm256_setzero_ps();
#define SUM(i) s = _mm256_add_ps(s, v##i);
  ATE_REP10(SUM)
#undef SUM
  alignas(32) float out[8];
  _mm256_store_ps(out, s);
  float total = 0;
  for (float x : out) total += x;
  return total;
}

ATE_AVX2 static int64_t hsum_epi32(__m256i v) {
  alignas(32) int32_t out[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(out), v);
  int64_t s = 0;
  for (int32_t x : out) s += x;
  return s;
}

// signed * signed via |a| * sign(x, a). Safe from int16 saturation for |v| <= 127.
ATE_AVX2 static inline __m256i mul_pairs(__m256i a, __m256i x) {
  const __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(x, a));
  return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
}

ATE_AVX2 int64_t dot_i8_avx2(const int8_t* a, const int8_t* x, size_t n) {
  int64_t total = 0;
  size_t i = 0;
  while (i < n) {
    // Flush often enough that the int32 lanes cannot overflow.
    const size_t end = (n - i > 65536) ? i + 65536 : n;
    __m256i acc = _mm256_setzero_si256();
    for (; i < end; i += 32) {
      const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
      const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
      acc = _mm256_add_epi32(acc, mul_pairs(va, vx));
    }
    total += hsum_epi32(acc);
  }
  return total;
}

ATE_AVX2 int64_t q4_rows_avx2(const uint8_t* w, const int8_t* x, size_t rows) {
  const __m128i low4 = _mm_set1_epi8(0x0F);
  const __m256i eight = _mm256_set1_epi8(8);
  int64_t total = 0;
  for (size_t r = 0; r < rows; ++r) {
    const uint8_t* row = w + r * kQ4RowBytes;
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = 0; i < kQ4RowBytes; i += 16) {
      const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i));
      const __m128i lo = _mm_and_si128(b, low4);
      const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), low4);
      const __m256i n = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
      const __m256i v = _mm256_sub_epi8(n, eight);
      const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 2 * i));
      acc = _mm256_add_epi32(acc, mul_pairs(v, vx));
    }
    total += hsum_epi32(acc);
  }
  return total;
}

ATE_AVX2 uint64_t read_avx2(const uint8_t* p, size_t bytes) {
  __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
  for (size_t i = 0; i < bytes; i += 128) {
    const __m256i* v = reinterpret_cast<const __m256i*>(p + i);
    a = _mm256_add_epi64(a, _mm256_loadu_si256(v));
    b = _mm256_add_epi64(b, _mm256_loadu_si256(v + 1));
    c = _mm256_add_epi64(c, _mm256_loadu_si256(v + 2));
    d = _mm256_add_epi64(d, _mm256_loadu_si256(v + 3));
  }
  alignas(32) uint64_t out[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(out),
                     _mm256_add_epi64(_mm256_add_epi64(a, b), _mm256_add_epi64(c, d)));
  return out[0] + out[1] + out[2] + out[3];
}

ATE_AVX2 uint64_t read_prefetch_avx2(const uint8_t* p, size_t bytes) {
  constexpr size_t kAhead = 1024;
  __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
  for (size_t i = 0; i < bytes; i += 128) {
    if (i + kAhead < bytes) {
      _mm_prefetch(reinterpret_cast<const char*>(p + i + kAhead), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(p + i + kAhead + 64), _MM_HINT_T0);
    }
    const __m256i* v = reinterpret_cast<const __m256i*>(p + i);
    a = _mm256_add_epi64(a, _mm256_loadu_si256(v));
    b = _mm256_add_epi64(b, _mm256_loadu_si256(v + 1));
    c = _mm256_add_epi64(c, _mm256_loadu_si256(v + 2));
    d = _mm256_add_epi64(d, _mm256_loadu_si256(v + 3));
  }
  alignas(32) uint64_t out[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(out),
                     _mm256_add_epi64(_mm256_add_epi64(a, b), _mm256_add_epi64(c, d)));
  return out[0] + out[1] + out[2] + out[3];
}

}  // namespace ate
#endif
