#include "benchmarks/kernels.hpp"

#include <cstring>

#include "core/util.hpp"
#include "hardware/scan.hpp"

#if defined(__aarch64__)
#define ATE_NEON 1
#include <arm_neon.h>
#endif

#include "benchmarks/kernels_internal.hpp"

namespace ate {

Backend resolve_backend(const std::string& name) {
  const CpuFeatures f = cpu_features();
  const bool avx2 = f.avx2 && f.fma;
  if (name == "auto") return avx2 ? Backend::Avx2 : f.neon ? Backend::Neon : Backend::Portable;
  if (name == "portable") return Backend::Portable;
  if (name == "avx2") {
    if (!avx2) throw Unavailable("backend avx2 is not supported on this CPU");
    return Backend::Avx2;
  }
  if (name == "neon") {
    if (!f.neon) throw Unavailable("backend neon is not supported on this CPU");
    return Backend::Neon;
  }
  throw UsageError("unknown backend '" + name + "' (auto, avx2, neon, portable)");
}

const char* backend_name(Backend b) {
  switch (b) {
    case Backend::Avx2: return "avx2";
    case Backend::Neon: return "neon";
    default: return "portable";
  }
}

// ---------------------------------------------------------------- f32 FMA


#ifdef ATE_NEON
static float fma_neon(uint64_t iters, float mul, float add) {
  const float32x4_t m = vdupq_n_f32(mul), a = vdupq_n_f32(add);
#define INIT(i) float32x4_t v##i = vdupq_n_f32(static_cast<float>(i) * 0.01f);
  ATE_REP20(INIT)
#undef INIT
  for (uint64_t k = 0; k < iters; ++k) {
#define STEP(i) v##i = vfmaq_f32(v##i, m, a);
    ATE_REP20(STEP)
#undef STEP
  }
  float32x4_t s = vdupq_n_f32(0);
#define SUM(i) s = vaddq_f32(s, v##i);
  ATE_REP20(SUM)
#undef SUM
  return vaddvq_f32(s);
}
#endif

static float fma_portable(uint64_t iters, float mul, float add) {
#define INIT(i) float v##i = static_cast<float>(i) * 0.01f;
  ATE_REP10(INIT)
#undef INIT
  for (uint64_t k = 0; k < iters; ++k) {
#define STEP(i) v##i = v##i * mul + add;
    ATE_REP10(STEP)
#undef STEP
  }
  float s = 0;
#define SUM(i) s += v##i;
  ATE_REP10(SUM)
#undef SUM
  return s;
}

float fma_chains(Backend b, uint64_t iters, float mul, float add) {
#ifdef ATE_X86
  if (b == Backend::Avx2) return fma_avx2(iters, mul, add);
#endif
#ifdef ATE_NEON
  if (b == Backend::Neon) return fma_neon(iters, mul, add);
#endif
  (void)b;
  return fma_portable(iters, mul, add);
}

int fma_chain_count(Backend b) { return b == Backend::Neon ? 20 : 10; }

double fma_flops_per_iter(Backend b) {
  const double lanes = b == Backend::Avx2 ? 8 : b == Backend::Neon ? 4 : 1;
  return fma_chain_count(b) * lanes * 2;
}

// ---------------------------------------------------------------- int8 dot

int64_t dot_i8_reference(const int8_t* a, const int8_t* x, size_t n) {
  int64_t s = 0;
  for (size_t i = 0; i < n; ++i) s += static_cast<int>(a[i]) * static_cast<int>(x[i]);
  return s;
}

#ifdef ATE_NEON
static int64_t dot_i8_neon(const int8_t* a, const int8_t* x, size_t n) {
  int64_t total = 0;
  size_t i = 0;
  while (i < n) {
    const size_t end = (n - i > 65536) ? i + 65536 : n;
    int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
    for (; i < end; i += 16) {
      const int8x16_t va = vld1q_s8(a + i), vx = vld1q_s8(x + i);
      s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(va), vget_low_s8(vx)));
      s1 = vpadalq_s16(s1, vmull_high_s8(va, vx));
    }
    total += vaddlvq_s32(s0) + vaddlvq_s32(s1);
  }
  return total;
}
#endif

int64_t dot_i8(Backend b, const int8_t* a, const int8_t* x, size_t n) {
#ifdef ATE_X86
  if (b == Backend::Avx2) return dot_i8_avx2(a, x, n);
#endif
#ifdef ATE_NEON
  if (b == Backend::Neon) return dot_i8_neon(a, x, n);
#endif
  (void)b;
  return dot_i8_reference(a, x, n);
}

// ---------------------------------------------------------------- 4-bit rows

int64_t q4_rows_reference(const uint8_t* w, const int8_t* x, size_t rows) {
  int64_t total = 0;
  for (size_t r = 0; r < rows; ++r) {
    const uint8_t* row = w + r * kQ4RowBytes;
    int32_t s = 0;
    for (size_t i = 0; i < kQ4RowBytes; ++i) {
      s += (static_cast<int>(row[i] & 0x0F) - 8) * x[2 * i];
      s += (static_cast<int>(row[i] >> 4) - 8) * x[2 * i + 1];
    }
    total += s;
  }
  return total;
}

#ifdef ATE_NEON
static int64_t q4_rows_neon(const uint8_t* w, const int8_t* x, size_t rows) {
  const uint8x16_t low4 = vdupq_n_u8(0x0F);
  const int8x16_t eight = vdupq_n_s8(8);
  int64_t total = 0;
  for (size_t r = 0; r < rows; ++r) {
    const uint8_t* row = w + r * kQ4RowBytes;
    int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
    for (size_t i = 0; i < kQ4RowBytes; i += 16) {
      const uint8x16_t b = vld1q_u8(row + i);
      const uint8x16_t lo = vandq_u8(b, low4), hi = vshrq_n_u8(b, 4);
      const int8x16_t a = vsubq_s8(vreinterpretq_s8_u8(vzip1q_u8(lo, hi)), eight);
      const int8x16_t c = vsubq_s8(vreinterpretq_s8_u8(vzip2q_u8(lo, hi)), eight);
      const int8x16_t xa = vld1q_s8(x + 2 * i), xc = vld1q_s8(x + 2 * i + 16);
      s0 = vpadalq_s16(s0, vmull_s8(vget_low_s8(a), vget_low_s8(xa)));
      s0 = vpadalq_s16(s0, vmull_high_s8(a, xa));
      s1 = vpadalq_s16(s1, vmull_s8(vget_low_s8(c), vget_low_s8(xc)));
      s1 = vpadalq_s16(s1, vmull_high_s8(c, xc));
    }
    total += vaddlvq_s32(s0) + vaddlvq_s32(s1);
  }
  return total;
}
#endif

int64_t q4_rows(Backend b, const uint8_t* w, const int8_t* x, size_t rows) {
#ifdef ATE_X86
  if (b == Backend::Avx2) return q4_rows_avx2(w, x, rows);
#endif
#ifdef ATE_NEON
  if (b == Backend::Neon) return q4_rows_neon(w, x, rows);
#endif
  (void)b;
  return q4_rows_reference(w, x, rows);
}

// ---------------------------------------------------------------- read

#ifdef ATE_NEON
static uint64_t read_neon(const uint8_t* p, size_t bytes) {
  uint64x2_t a = vdupq_n_u64(0), b = a, c = a, d = a, e = a, f = a, g = a, h = a;
  for (size_t i = 0; i < bytes; i += 128) {
    const uint64_t* v = reinterpret_cast<const uint64_t*>(p + i);
    a = vaddq_u64(a, vld1q_u64(v));
    b = vaddq_u64(b, vld1q_u64(v + 2));
    c = vaddq_u64(c, vld1q_u64(v + 4));
    d = vaddq_u64(d, vld1q_u64(v + 6));
    e = vaddq_u64(e, vld1q_u64(v + 8));
    f = vaddq_u64(f, vld1q_u64(v + 10));
    g = vaddq_u64(g, vld1q_u64(v + 12));
    h = vaddq_u64(h, vld1q_u64(v + 14));
  }
  a = vaddq_u64(vaddq_u64(a, b), vaddq_u64(c, d));
  e = vaddq_u64(vaddq_u64(e, f), vaddq_u64(g, h));
  return vaddvq_u64(vaddq_u64(a, e));
}
#endif

uint64_t read_sum_prefetch(Backend b, const uint8_t* p, size_t bytes) {
#ifdef ATE_X86
  if (b == Backend::Avx2) return read_prefetch_avx2(p, bytes);
#endif
  return read_sum(b, p, bytes);
}

uint64_t read_sum(Backend b, const uint8_t* p, size_t bytes) {
#ifdef ATE_X86
  if (b == Backend::Avx2) return read_avx2(p, bytes);
#endif
#ifdef ATE_NEON
  if (b == Backend::Neon) return read_neon(p, bytes);
#endif
  (void)b;
  uint64_t s = 0;
  for (size_t i = 0; i < bytes; i += 8) {
    uint64_t v;
    std::memcpy(&v, p + i, 8);
    s += v;
  }
  return s;
}

}  // namespace ate
