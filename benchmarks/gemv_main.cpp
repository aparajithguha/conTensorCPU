// ate-gemv: checks the BF16 matrix-vector kernel against double precision, over shapes that cover
// every leftover row and column case. Exit code 2: this CPU cannot run it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cpu/gemv_bf16.hpp"

namespace {

float value(uint16_t h) {
  const uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

}  // namespace

int main() {
  if (!ate::gemv_bf16_supported()) {
    std::printf("skipped: no AVX2/FMA\n");
    return 2;
  }
  std::mt19937 rng(3);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int cases = 0, bad = 0;
  double worst = 0.0;
  for (const int64_t cols : {1, 7, 8, 15, 16, 17, 31, 32, 33, 512, 2880, 2881, 4096}) {
    for (const int64_t rows : {1, 2, 3, 4, 5, 7, 8, 9, 64, 513}) {
      const size_t stride = static_cast<size_t>(cols) + 3;
      std::vector<uint16_t> w(stride * rows);
      std::vector<float> x(cols), y(rows + 1, -123.0f);
      for (auto & h : w) {
        const float f = normal(rng) * 0.1f;
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        h = static_cast<uint16_t>(bits >> 16);
      }
      for (auto & f : x) f = normal(rng);
      const int64_t cut = rows / 3;  // two separate ranges, as two threads would take them
      ate::gemv_bf16(w.data(), stride, x.data(), y.data(), cols, 0, cut);
      ate::gemv_bf16(w.data(), stride, x.data(), y.data(), cols, cut, rows);
      for (int64_t r = 0; r < rows; ++r) {
        double sum = 0.0, size = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
          const double term = static_cast<double>(value(w[r * stride + c])) * x[c];
          sum += term, size += std::fabs(term);
        }
        const double error = size > 0 ? std::fabs(y[r] - sum) / size : std::fabs(y[r] - sum);
        worst = std::max(worst, error);
        bad += !(error <= 2e-6);
      }
      bad += y[rows] != -123.0f;  // nothing written past the range
      ++cases;
    }
  }
  std::printf("check: %d shapes, largest error against double precision %.2g of the summed size  %s\n", cases, worst,
              bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}
