#include "core/synthetic.hpp"

#include "core/util.hpp"

namespace ate {

std::vector<float> synthetic_f32(size_t n, uint64_t seed, float scale) {
  Rng rng(seed);
  std::vector<float> v(n);
  for (auto& x : v) {
    const int32_t k = static_cast<int32_t>(rng.next() >> 40) - (1 << 23);  // 24 random bits
    x = static_cast<float>(k) * (scale / static_cast<float>(1 << 23));
  }
  return v;
}

uint64_t fingerprint(const void* data, size_t bytes) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ULL;
  return h;
}

}  // namespace ate
