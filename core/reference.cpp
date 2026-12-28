#include "core/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace ate::ref {

float half_to_float(uint16_t h) {
  const int sign = h >> 15, exp = (h >> 10) & 0x1F, frac = h & 0x3FF;
  double v;
  if (exp == 0) v = std::ldexp(frac, -24);
  else if (exp == 31) v = frac ? NAN : INFINITY;
  else v = std::ldexp(1024 + frac, exp - 25);
  return static_cast<float>(sign ? -v : v);
}

static uint16_t u16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}

Vec decode_f16(const uint8_t* data, size_t n) {
  Vec out(n);
  for (size_t i = 0; i < n; ++i) out[i] = half_to_float(u16(data + 2 * i));
  return out;
}

Vec decode_q8_0(const uint8_t* data, size_t n) {
  Vec out(n);
  for (size_t b = 0; b < n / 32; ++b) {
    const uint8_t* block = data + b * 34;  // f16 scale, 32 int8
    const float d = half_to_float(u16(block));
    for (size_t j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<int8_t>(block[2 + j]);
  }
  return out;
}

Vec decode_q4_0(const uint8_t* data, size_t n) {
  Vec out(n);
  for (size_t b = 0; b < n / 32; ++b) {
    const uint8_t* block = data + b * 18;  // f16 scale, 16 bytes of nibbles
    const float d = half_to_float(u16(block));
    for (size_t j = 0; j < 16; ++j) {
      out[b * 32 + j] = d * static_cast<float>((block[2 + j] & 0x0F) - 8);
      out[b * 32 + j + 16] = d * static_cast<float>((block[2 + j] >> 4) - 8);
    }
  }
  return out;
}

// Q4_K: 256 values per 144-byte block. Two f16 super-scales, 12 bytes holding
// 8 six-bit scales and 8 six-bit minimums, then 128 bytes of 4-bit values.
Vec decode_q4_k(const uint8_t* data, size_t n) {
  Vec out(n);
  for (size_t b = 0; b < n / 256; ++b) {
    const uint8_t* block = data + b * 144;
    const float d = half_to_float(u16(block)), dmin = half_to_float(u16(block + 2));
    const uint8_t* s = block + 4;
    const uint8_t* q = block + 16;
    int scale[8], minimum[8];
    for (int j = 0; j < 4; ++j) {
      scale[j] = s[j] & 63;
      minimum[j] = s[j + 4] & 63;
      scale[j + 4] = (s[j + 8] & 0x0F) | ((s[j] >> 6) << 4);
      minimum[j + 4] = (s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4);
    }
    // Groups of 32 values: sub-block pairs share 32 bytes (low then high nibble).
    for (int pair = 0; pair < 4; ++pair) {
      for (int half = 0; half < 2; ++half) {
        const int sub = pair * 2 + half;
        for (int l = 0; l < 32; ++l) {
          const uint8_t byte = q[pair * 32 + l];
          const int v = half ? byte >> 4 : byte & 0x0F;
          out[b * 256 + static_cast<size_t>(sub) * 32 + static_cast<size_t>(l)] =
              d * static_cast<float>(scale[sub]) * static_cast<float>(v) -
              dmin * static_cast<float>(minimum[sub]);
        }
      }
    }
  }
  return out;
}

// MXFP4: one shared power-of-two scale (E8M0) per 32 values, each value E2M1.
Vec decode_mxfp4(const uint8_t* data, size_t n) {
  static const double kE2M1[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6};
  Vec out(n);
  for (size_t b = 0; b < n / 32; ++b) {
    const uint8_t* block = data + b * 17;  // exponent byte, 16 bytes of nibbles
    const int exponent = static_cast<int>(block[0]) - 127;
    for (size_t j = 0; j < 16; ++j) {
      out[b * 32 + j] = static_cast<float>(std::ldexp(kE2M1[block[1 + j] & 0x0F], exponent));
      out[b * 32 + j + 16] = static_cast<float>(std::ldexp(kE2M1[block[1 + j] >> 4], exponent));
    }
  }
  return out;
}

Vec matmul(const Vec& w, size_t rows, size_t cols, const Vec& x, size_t n) {
  Vec y(rows * n);
  for (size_t r = 0; r < n; ++r)
    for (size_t i = 0; i < rows; ++i) {
      double s = 0;
      for (size_t j = 0; j < cols; ++j)
        s += static_cast<double>(w[i * cols + j]) * static_cast<double>(x[r * cols + j]);
      y[r * rows + i] = static_cast<float>(s);
    }
  return y;
}

Vec rms_norm(const Vec& x, double eps) {
  double sum = 0;
  for (float v : x) sum += static_cast<double>(v) * v;
  const double scale = 1.0 / std::sqrt(sum / static_cast<double>(x.size()) + eps);
  Vec out(x.size());
  for (size_t i = 0; i < x.size(); ++i) out[i] = static_cast<float>(x[i] * scale);
  return out;
}

Vec silu(const Vec& x) {
  Vec out(x.size());
  for (size_t i = 0; i < x.size(); ++i) out[i] = static_cast<float>(x[i] / (1.0 + std::exp(-static_cast<double>(x[i]))));
  return out;
}

Vec gelu(const Vec& x) {
  Vec out(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    const double v = x[i];
    out[i] = static_cast<float>(0.5 * v * (1.0 + std::tanh(0.7978845608028654 * v * (1.0 + 0.044715 * v * v))));
  }
  return out;
}

Vec softmax(const Vec& x) {
  const double top = *std::max_element(x.begin(), x.end());
  double sum = 0;
  Vec out(x.size());
  for (size_t i = 0; i < x.size(); ++i) sum += std::exp(x[i] - top);
  for (size_t i = 0; i < x.size(); ++i) out[i] = static_cast<float>(std::exp(x[i] - top) / sum);
  return out;
}

Vec causal_attention(const Vec& q, const Vec& k, const Vec& v, size_t positions, size_t dim) {
  Vec out(positions * dim);
  const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
  for (size_t t = 0; t < positions; ++t) {
    Vec scores(t + 1);
    for (size_t u = 0; u <= t; ++u) {
      double s = 0;
      for (size_t j = 0; j < dim; ++j) s += static_cast<double>(q[t * dim + j]) * k[u * dim + j];
      scores[u] = static_cast<float>(s * scale);
    }
    const Vec p = softmax(scores);
    for (size_t j = 0; j < dim; ++j) {
      double s = 0;
      for (size_t u = 0; u <= t; ++u) s += static_cast<double>(p[u]) * v[u * dim + j];
      out[t * dim + j] = static_cast<float>(s);
    }
  }
  return out;
}

Vec rope(const Vec& x, size_t positions, size_t dim, double base) {
  Vec out(x.size());
  for (size_t t = 0; t < positions; ++t)
    for (size_t j = 0; j < dim / 2; ++j) {
      const double angle = static_cast<double>(t) * std::pow(base, -2.0 * static_cast<double>(j) / static_cast<double>(dim));
      const double a = x[t * dim + 2 * j], b = x[t * dim + 2 * j + 1];
      out[t * dim + 2 * j] = static_cast<float>(a * std::cos(angle) - b * std::sin(angle));
      out[t * dim + 2 * j + 1] = static_cast<float>(a * std::sin(angle) + b * std::cos(angle));
    }
  return out;
}

Vec rope_partial(const Vec& x, size_t positions, size_t dim, size_t n_rot, double base) {
  Vec out = x;
  const size_t half = n_rot / 2;
  for (size_t t = 0; t < positions; ++t)
    for (size_t j = 0; j < half; ++j) {
      const double angle = static_cast<double>(t) * std::pow(base, -2.0 * static_cast<double>(j) / static_cast<double>(n_rot));
      const double a = x[t * dim + j], b = x[t * dim + j + half];
      out[t * dim + j] = static_cast<float>(a * std::cos(angle) - b * std::sin(angle));
      out[t * dim + j + half] = static_cast<float>(a * std::sin(angle) + b * std::cos(angle));
    }
  return out;
}

Vec indexed_attention(const Vec& q, const Vec& keys, const Vec& values, const Vec& index_q, const Vec& index_keys,
                      size_t positions, size_t dim, size_t index_dim, int budget) {
  const Vec relevance = matmul(index_keys, positions, index_dim, index_q, 1);
  const std::vector<int> chosen = top_k(relevance, budget);
  Vec scores;
  for (int p : chosen) {
    double s = 0;
    for (size_t j = 0; j < dim; ++j) s += static_cast<double>(q[j]) * keys[static_cast<size_t>(p) * dim + j];
    scores.push_back(static_cast<float>(s / std::sqrt(static_cast<double>(dim))));
  }
  const Vec weight = softmax(scores);
  Vec out(dim);
  for (size_t j = 0; j < dim; ++j) {
    double s = 0;
    for (size_t i = 0; i < chosen.size(); ++i)
      s += static_cast<double>(weight[i]) * values[static_cast<size_t>(chosen[i]) * dim + j];
    out[j] = static_cast<float>(s);
  }
  return out;
}

std::vector<int> top_k(const Vec& x, int k) {
  std::vector<int> index(x.size());
  std::iota(index.begin(), index.end(), 0);
  std::stable_sort(index.begin(), index.end(),
                   [&](int a, int b) { return x[static_cast<size_t>(a)] > x[static_cast<size_t>(b)]; });
  index.resize(static_cast<size_t>(k));
  return index;
}

Vec delta_update(const Vec& state, const Vec& key, const Vec& value, float g, float beta) {
  const size_t kd = key.size(), vd = value.size();
  Vec out(state.size());
  for (size_t i = 0; i < vd; ++i) {
    double read = 0;
    for (size_t j = 0; j < kd; ++j) read += static_cast<double>(g) * state[i * kd + j] * key[j];
    const double delta = beta * (value[i] - read);
    for (size_t j = 0; j < kd; ++j)
      out[i * kd + j] = static_cast<float>(static_cast<double>(g) * state[i * kd + j] + delta * key[j]);
  }
  return out;
}

}  // namespace ate::ref
