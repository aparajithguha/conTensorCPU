#include "backends/cpu/attn_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#define ATE_ATTN_X86
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define ATE_ATTN_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define ATE_ATTN_AVX2
#endif
#if defined(__GNUC__) || defined(__clang__)
#define ATE_NOINLINE __attribute__((noinline))
#else
#define ATE_NOINLINE __declspec(noinline)
#endif
#endif

namespace ate {
namespace {

#ifdef ATE_ATTN_X86

constexpr int kMaxDim = 512;  // widest head (Gemma 4's full-history layers)
constexpr int kLanes = 8;    // query heads handled together
constexpr int kRun = 32;      // terms per partial score sum (dim is a multiple of it)
constexpr int kBlockValues = 64 * 128;  // K (and V) values per block: 64 rows of up to 128, fewer of wider heads

// exp(x) for eight floats; exactly 0 below the smallest normal result, including -inf.
ATE_ATTN_AVX2 inline __m256 exp8(__m256 x) {
  const __m256 lo = _mm256_set1_ps(-87.0f);
  const __m256 keep = _mm256_cmp_ps(x, lo, _CMP_GE_OQ);
  x = _mm256_min_ps(_mm256_max_ps(x, lo), _mm256_set1_ps(88.0f));
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
  p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(e)), keep);
}

ATE_ATTN_AVX2 inline void load_row(const uint16_t * src, float * dst, int dim) {
  for (int d = 0; d < dim; d += 8) {
    _mm256_store_ps(dst + d, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + d))));
  }
}

ATE_ATTN_AVX2 inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }

// Query tokens [t0, t0 + nt) of query heads [first, first + n_q) against KV head h,
// rows [begin, end). Writes M, S and the output sum for token t0 + t and query head
// first + l to dst + t * tok_stride + l * head_stride.
template <int kWidth>  // the arrays on the stack are sized for heads up to this wide
ATE_ATTN_AVX2 ATE_NOINLINE void group_chunk_sized(const AttnDecode & a, int h, int first, int n_q, int t0, int nt,
                                                  int64_t begin, int64_t end, float * dst, size_t tok_stride,
                                                  size_t head_stride) {
  constexpr int kTok = kAttnTokensPerUnit;
  constexpr int kBlock = kBlockValues / kWidth;  // KV rows per block, a multiple of 8
  const int dim = a.dim;
  alignas(32) float qt[kTok][kWidth][kLanes];    // queries, transposed and pre-scaled
  alignas(32) float kf[kBlock][kWidth];
  alignas(32) float vf[kBlock][kWidth];
  alignas(32) float w[kBlock][kLanes];
  alignas(32) float out[kTok][kLanes][kWidth];   // output sums, one row per token and query head
  alignas(32) float add[kTok][kBlock];
  int64_t row[kBlock];

  const size_t q_head = a.q_head ? a.q_head : static_cast<size_t>(dim);
  const size_t q_token = a.q_token ? a.q_token : q_head * a.n_head;
  const size_t mask_token = a.mask_token ? a.mask_token : static_cast<size_t>(a.n_kv);
  for (int t = 0; t < nt; ++t) {
    const float * q = a.q + (t0 + t) * q_token;
    for (int d = 0; d < dim; ++d) {
      for (int l = 0; l < kLanes; ++l) qt[t][d][l] = l < n_q ? q[static_cast<size_t>(first + l) * q_head + d] * a.scale : 0.0f;
    }
    std::memset(out[t], 0, sizeof(out[t]));
  }

  const float ninf = -std::numeric_limits<float>::infinity();
  __m256 M[kTok], S[kTok];
  for (int t = 0; t < nt; ++t) M[t] = _mm256_set1_ps(ninf), S[t] = _mm256_setzero_ps();

  for (int64_t ic = begin; ic < end;) {
    // Collect the next block of rows that at least one token may see.
    int n = 0;
    for (; ic < end && n < kBlock; ++ic) {
      bool seen = false;
      for (int t = 0; t < nt; ++t) {
        const float m = a.mask ? f16_to_f32(a.mask[(t0 + t) * mask_token + ic]) : 0.0f;
        add[t][n] = m;
        seen |= m != ninf;
      }
      if (!seen) continue;
      row[n] = ic;
      ++n;
    }
    if (n == 0) break;

    for (int r = 0; r < n; ++r) {
      const int64_t next = row[r] + a.read_ahead;
      if (a.read_ahead > 0 && next < end) {
        for (int d = 0; d < dim; d += 32) {  // 32 F16 values are one cache line
          _mm_prefetch(reinterpret_cast<const char *>(a.k + next * a.kv_row + h * a.kv_head + d), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char *>(a.v + next * a.kv_row + h * a.kv_head + d), _MM_HINT_T0);
        }
      }
      load_row(a.k + row[r] * a.kv_row + h * a.kv_head, kf[r], dim);
      load_row(a.v + row[r] * a.kv_row + h * a.kv_head, vf[r], dim);
    }
    const int padded = (n + 7) & ~7;
    for (int r = n; r < padded; ++r) {
      std::memset(kf[r], 0, sizeof(float) * dim);
      std::memset(vf[r], 0, sizeof(float) * dim);
      for (int t = 0; t < nt; ++t) add[t][r] = ninf;
    }

    for (int t = 0; t < nt; ++t) {
      // Scores: eight rows by eight query heads at a time. The sum is built from
      // short runs: one long F32 running sum would lose precision.
      __m256 top = _mm256_set1_ps(ninf);
      for (int r = 0; r < padded; r += 8) {
        __m256 total[8];
        for (auto & x : total) x = _mm256_setzero_ps();
        for (int base = 0; base < dim; base += kRun) {
          __m256 s[8];
          for (auto & x : s) x = _mm256_setzero_ps();
          for (int d = base; d < base + kRun; ++d) {
            const __m256 qd = _mm256_load_ps(qt[t][d]);
#define ATE_DOT(i) s[i] = _mm256_fmadd_ps(_mm256_broadcast_ss(&kf[r + i][d]), qd, s[i]);
            ATE_DOT(0) ATE_DOT(1) ATE_DOT(2) ATE_DOT(3) ATE_DOT(4) ATE_DOT(5) ATE_DOT(6) ATE_DOT(7)
#undef ATE_DOT
          }
          for (int i = 0; i < 8; ++i) total[i] = _mm256_add_ps(total[i], s[i]);
        }
        for (int i = 0; i < 8; ++i) {
          const __m256 score = _mm256_add_ps(total[i], _mm256_broadcast_ss(&add[t][r + i]));
          _mm256_store_ps(w[r + i], score);
          top = _mm256_max_ps(top, score);
        }
      }

      // Online softmax: rescale what is already summed to the new maximum.
      const __m256 newM = _mm256_max_ps(M[t], top);
      const __m256 alpha = exp8(_mm256_sub_ps(M[t], newM));
      S[t] = _mm256_mul_ps(S[t], alpha);
      M[t] = newM;
      for (int r = 0; r < padded; ++r) {
        const __m256 p = exp8(_mm256_sub_ps(_mm256_load_ps(w[r]), newM));
        _mm256_store_ps(w[r], p);
        S[t] = _mm256_add_ps(S[t], p);
      }

      alignas(32) float al[kLanes];
      _mm256_store_ps(al, alpha);

      // Output sums: two query heads by 32 values at a time.
      for (int l = 0; l < n_q; l += 2) {
        const __m256 a0 = _mm256_broadcast_ss(&al[l]), a1 = _mm256_broadcast_ss(&al[l + 1]);
        for (int base = 0; base < dim; base += 32) {
          __m256 x[4], y[4];
          for (int i = 0; i < 4; ++i) {
            x[i] = _mm256_mul_ps(a0, _mm256_load_ps(out[t][l] + base + 8 * i));
            y[i] = _mm256_mul_ps(a1, _mm256_load_ps(out[t][l + 1] + base + 8 * i));
          }
          for (int r = 0; r < padded; ++r) {
            const __m256 w0 = _mm256_broadcast_ss(&w[r][l]), w1 = _mm256_broadcast_ss(&w[r][l + 1]);
#define ATE_MAD(i)                                            \
  {                                                           \
    const __m256 val = _mm256_load_ps(vf[r] + base + 8 * i);  \
    x[i] = _mm256_fmadd_ps(w0, val, x[i]);                    \
    y[i] = _mm256_fmadd_ps(w1, val, y[i]);                    \
  }
            ATE_MAD(0) ATE_MAD(1) ATE_MAD(2) ATE_MAD(3)
#undef ATE_MAD
          }
          for (int i = 0; i < 4; ++i) {
            _mm256_store_ps(out[t][l] + base + 8 * i, x[i]);
            _mm256_store_ps(out[t][l + 1] + base + 8 * i, y[i]);
          }
        }
      }
    }
  }

  for (int t = 0; t < nt; ++t) {
    alignas(32) float m_out[kLanes], s_out[kLanes];
    _mm256_store_ps(m_out, M[t]);
    _mm256_store_ps(s_out, S[t]);
    for (int l = 0; l < n_q; ++l) {
      float * p = dst + t * tok_stride + l * head_stride;
      p[0] = m_out[l];
      p[1] = s_out[l];
      std::memcpy(p + 2, out[t][l], sizeof(float) * dim);
    }
  }
}

template <typename... Args>
void group_chunk(const AttnDecode & a, Args... args) {
  if (a.dim <= 128) group_chunk_sized<128>(a, args...);
  else if (a.dim <= 256) group_chunk_sized<256>(a, args...);
  else group_chunk_sized<kMaxDim>(a, args...);
}

#endif  // ATE_ATTN_X86

}  // namespace

bool attn_decode_supported(int dim, int n_head, int n_head_kv) {
#ifdef ATE_ATTN_X86
  if (dim <= 0 || dim > kMaxDim || dim % 32 != 0 || n_head_kv <= 0 || n_head <= 0 || n_head % n_head_kv != 0) return false;
  // Heads are accumulated in pairs; an odd group would touch a neighbour's lane.
  const int group = n_head / n_head_kv;
  if (group % 2 != 0) return false;
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#elif defined(__AVX2__)
  return true;
#else
  return false;
#endif
#else
  (void)dim, (void)n_head, (void)n_head_kv;
  return false;
#endif
}

void attn_decode_chunk(const AttnDecode & a, int64_t begin, int64_t end, float * partial) {
#ifdef ATE_ATTN_X86
  const int group = a.n_head / a.n_head_kv;
  const size_t stride = static_cast<size_t>(2 + a.dim);
  if (a.read_first) {
    for (int64_t i = begin; i < end; ++i) {
      for (size_t e = 0; e < a.kv_row; e += 32) {
        _mm_prefetch(reinterpret_cast<const char *>(a.k + i * a.kv_row + e), _MM_HINT_T1);
        _mm_prefetch(reinterpret_cast<const char *>(a.v + i * a.kv_row + e), _MM_HINT_T1);
      }
    }
  }
  for (int h = 0; h < a.n_head_kv; ++h) {
    for (int g = 0; g < group; g += kLanes) {
      const int first = h * group + g;
      group_chunk(a, h, first, std::min(kLanes, group - g), 0, 1, begin, end, partial + first * stride, 0, stride);
    }
  }
#else
  (void)a, (void)begin, (void)end, (void)partial;
#endif
}

namespace {

// Merges the parts for one query head, adds its sink and writes the dim output values.
void finish_head(const AttnDecode & a, int head, const float * const * parts, size_t offset, int n_parts, float * o) {
  const int dim = a.dim;
  float M = a.sinks ? a.sinks[head] : -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n_parts; ++i) M = std::max(M, parts[i][offset]);
  float S = a.sinks ? std::exp(a.sinks[head] - M) : 0.0f;
  std::memset(o, 0, sizeof(float) * dim);
  for (int i = 0; i < n_parts; ++i) {
    const float * p = parts[i] + offset;
    if (p[1] == 0.0f) continue;  // no rows in this part
    const float f = std::exp(p[0] - M);
    S += f * p[1];
    for (int d = 0; d < dim; ++d) o[d] += f * p[2 + d];
  }
  const float inv = S == 0.0f ? 0.0f : 1.0f / S;
  for (int d = 0; d < dim; ++d) o[d] *= inv;
}

}  // namespace

void attn_decode_combine(const AttnDecode & a, const float * const * partials, int n_partials, float * out) {
  for (int h = 0; h < a.n_head; ++h) {
    finish_head(a, h, partials, h * static_cast<size_t>(2 + a.dim), n_partials, out + static_cast<size_t>(h) * a.dim);
  }
}

void attn_decode_unit(const AttnDecode & a, int unit, float * out) {
#ifdef ATE_ATTN_X86
  const int group = a.n_head / a.n_head_kv;
  const int h = unit % a.n_head_kv;
  const int t0 = unit / a.n_head_kv * kAttnTokensPerUnit;
  const int nt = std::min(kAttnTokensPerUnit, a.n_tokens - t0);
  const size_t stride = static_cast<size_t>(2 + a.dim);
  for (int g = 0; g < group; g += kLanes) {
    const int first = h * group + g;
    const int n_q = std::min(kLanes, group - g);
    float part[kAttnTokensPerUnit * kLanes * (2 + kMaxDim)];
    group_chunk(a, h, first, n_q, t0, nt, 0, a.n_kv, part, kLanes * stride, stride);
    const float * parts[1] = {part};
    for (int t = 0; t < nt; ++t) {
      for (int l = 0; l < n_q; ++l) {
        finish_head(a, first + l, parts, (t * kLanes + l) * stride, 1,
                    out + (static_cast<size_t>(t0 + t) * a.n_head + first + l) * a.dim);
      }
    }
  }
#else
  (void)a, (void)unit, (void)out;
#endif
}

}  // namespace ate
