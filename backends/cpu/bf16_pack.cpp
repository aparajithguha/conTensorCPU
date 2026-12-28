#include "backends/cpu/bf16_pack.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define ATE_PACK_X86 1
#include <immintrin.h>
#define ATE_PACK_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace ate {

int read_ahead = [] {
  const char * e = std::getenv("ATE_AHEAD");
  return e ? std::max(0, std::atoi(e)) : 0;
}();

namespace {

constexpr int kEscape = 7;           // code for "this value is in the exception list"
constexpr uint8_t kEscapeHigh = 32;  // decodes to about 1e-19: normal, and too small to change a sum

// The decoder hands out 32 floats in four registers of eight. This is where column c of a block has
// to be stored so that the registers come out in column order. The order is chosen so that decoding
// needs as few byte shuffles as possible, which is what these CPUs do slowest.
inline int slot_of(int c) {
  const int k = c / 8, e = c % 8;
  return (k >= 2 ? 8 : 0) + k % 2 + (e < 4 ? 2 * e : 16 + 2 * (e - 4));
}

// For every base, the high byte (sign and upper exponent bits) of each of the 16 codes.
struct Lut {
  alignas(16) uint8_t high[128][16];
  Lut() {
    for (int base = 0; base < 128; ++base) {
      for (int d = 0; d < 8; ++d) {
        const uint8_t h = d == kEscape ? kEscapeHigh : static_cast<uint8_t>(std::max(base - d, 0));
        high[base][d] = h;
        high[base][d + 8] = h | 0x80;
      }
    }
  }
};
const Lut kLut;

}  // namespace

PackedBf16 bf16_pack(const uint16_t * w, int64_t n_row, int64_t n_col) {
  PackedBf16 p;
  p.n_row = n_row;
  p.n_col = n_col;
  p.n_block = (n_col + kPackBlock - 1) / kPackBlock;
  p.data.assign(static_cast<size_t>(n_row * p.n_block) * kPackBlockBytes, 0);
  p.exc_start.reserve(n_row + 1);
  for (int64_t r = 0; r < n_row; ++r) {
    p.exc_start.push_back(p.exc_col.size());
    for (int64_t b = 0; b < p.n_block; ++b) {
      const int64_t first = b * kPackBlock;
      const int n = static_cast<int>(std::min<int64_t>(kPackBlock, n_col - first));
      const uint16_t * v = w + r * n_col + first;
      int base = 0;
      for (int c = 0; c < n; ++c) base = std::max(base, (v[c] >> 8) & 0x7F);
      uint8_t * block = p.data.data() + static_cast<size_t>(r * p.n_block + b) * kPackBlockBytes;
      block[0] = static_cast<uint8_t>(base);
      // columns past the end stay zero bytes: a finite value that is multiplied by x = 0
      for (int c = 0; c < n; ++c) {
        int d = base - ((v[c] >> 8) & 0x7F);
        if (d >= kEscape) {
          d = kEscape;
          p.exc_col.push_back(static_cast<uint32_t>(first + c));
          p.exc_value.push_back(v[c]);
        }
        const int code = d | ((v[c] >> 15) << 3);
        const int slot = slot_of(c);
        block[1 + slot % 16] |= static_cast<uint8_t>(code << (slot / 16 * 4));  // slots 16.. use the high half
        block[17 + slot] = static_cast<uint8_t>(v[c]);
      }
    }
  }
  p.exc_start.push_back(p.exc_col.size());
  return p;
}

#ifdef ATE_PACK_X86
namespace {

inline float bf16_value(uint16_t h) {
  const uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

ATE_PACK_AVX2 inline void decode(const uint8_t * block, __m256 * f) {
  // the 16 code bytes in both halves; the second half takes the upper four bits of each
  const __m256i n = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(block + 1)));
  const __m256i codes = _mm256_and_si256(_mm256_srlv_epi32(n, _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4)), _mm256_set1_epi8(0x0F));
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(kLut.high[block[0] & 127])));
  const __m256i high = _mm256_shuffle_epi8(lut, codes);
  const __m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(block + 17));
  const __m256i lo = _mm256_unpacklo_epi8(low, high);
  const __m256i hi = _mm256_unpackhi_epi8(low, high);
  // a BF16 value is the upper half of a float: shift the even ones up, mask the odd ones in place
  const __m256i upper = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
  f[0] = _mm256_castsi256_ps(_mm256_slli_epi32(lo, 16));
  f[1] = _mm256_castsi256_ps(_mm256_and_si256(lo, upper));
  f[2] = _mm256_castsi256_ps(_mm256_slli_epi32(hi, 16));
  f[3] = _mm256_castsi256_ps(_mm256_and_si256(hi, upper));
}

// N rows at once, so each piece of x is loaded once for all of them.
template <int N>
ATE_PACK_AVX2 void rows(const PackedBf16 & p, const float * x, float * y, int64_t first) {
  const size_t stride = static_cast<size_t>(p.n_block) * kPackBlockBytes;
  const uint8_t * row = p.data.data() + static_cast<size_t>(first) * stride;
  __m256 a[N], b[N], f[4];
  const int ahead = read_ahead;
  for (int r = 0; r < N; ++r) a[r] = b[r] = _mm256_setzero_ps();
  for (int64_t j = 0; j < p.n_block; ++j) {
    const float * xj = x + j * kPackBlock;
    const __m256 x0 = _mm256_loadu_ps(xj), x1 = _mm256_loadu_ps(xj + 8), x2 = _mm256_loadu_ps(xj + 16),
                 x3 = _mm256_loadu_ps(xj + 24);
    for (int r = 0; r < N; ++r) {
      if (ahead) ask_ahead(row + r * stride + j * kPackBlockBytes, ahead);
      decode(row + r * stride + j * kPackBlockBytes, f);
      a[r] = _mm256_fmadd_ps(f[2], x2, _mm256_fmadd_ps(f[0], x0, a[r]));
      b[r] = _mm256_fmadd_ps(f[3], x3, _mm256_fmadd_ps(f[1], x1, b[r]));
    }
  }
  for (int r = 0; r < N; ++r) {
    const __m256 s = _mm256_add_ps(a[r], b[r]);
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    q = _mm_add_ss(q, _mm_movehdup_ps(q));
    float out = _mm_cvtss_f32(q);
    for (uint64_t e = p.exc_start[first + r]; e < p.exc_start[first + r + 1]; ++e) {
      out += bf16_value(p.exc_value[e]) * x[p.exc_col[e]];
    }
    y[first + r] = out;
  }
}

}  // namespace

bool bf16_pack_supported() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }

ATE_PACK_AVX2 void bf16_unpack_row(const PackedBf16 & p, int64_t row, uint16_t * out) {
  const uint8_t * block = p.data.data() + static_cast<size_t>(row * p.n_block) * kPackBlockBytes;
  for (int64_t j = 0; j < p.n_block; ++j, block += kPackBlockBytes) {
    __m256 f[4];
    decode(block, f);
    uint32_t bits[kPackBlock];
    for (int k = 0; k < 4; ++k) _mm256_storeu_si256(reinterpret_cast<__m256i *>(bits + 8 * k), _mm256_castps_si256(f[k]));
    for (int c = 0; c < kPackBlock && j * kPackBlock + c < p.n_col; ++c) {
      out[j * kPackBlock + c] = static_cast<uint16_t>(bits[c] >> 16);
    }
  }
  for (uint64_t e = p.exc_start[row]; e < p.exc_start[row + 1]; ++e) out[p.exc_col[e]] = p.exc_value[e];
}

ATE_PACK_AVX2 void bf16_packed_gemv(const PackedBf16 & p, const float * x, float * y, int64_t begin, int64_t end) {
  int64_t r = begin;
  for (; r + 4 <= end; r += 4) rows<4>(p, x, y, r);
  for (; r < end; ++r) rows<1>(p, x, y, r);
}

#else

bool bf16_pack_supported() { return false; }
void bf16_unpack_row(const PackedBf16 &, int64_t, uint16_t *) {}
void bf16_packed_gemv(const PackedBf16 &, const float *, float *, int64_t, int64_t) {}

#endif

}  // namespace ate
