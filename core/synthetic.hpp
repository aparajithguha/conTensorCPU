// Deterministic synthetic tensors. Values depend only on the seed: no maths
// library calls, so every platform produces the same bits.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ate {

// Uniform values in [-scale, scale).
std::vector<float> synthetic_f32(size_t n, uint64_t seed, float scale = 1.0f);

// FNV-1a, used to confirm that two machines generated identical data.
uint64_t fingerprint(const void* data, size_t bytes);

}  // namespace ate
