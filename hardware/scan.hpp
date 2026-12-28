// Hardware and operating system detection. Values that cannot be read are
// reported as "unavailable" rather than guessed. No host or user names.
#pragma once
#include <cstdint>
#include <memory>

#include "core/json.hpp"

namespace ate {

struct CpuFeatures {
  bool avx = false, avx2 = false, fma = false, f16c = false, avx512f = false;
  bool neon = false, dotprod = false;
};

CpuFeatures cpu_features();
uint64_t total_ram_bytes();
uint64_t available_ram_bytes();
uint64_t peak_memory_bytes();  // most this process has held; 0 if unknown
Json scan_hardware();

// Effective CPU clock, where the OS exposes it (Windows). 0 means unavailable.
class FreqSampler {
 public:
  FreqSampler();
  ~FreqSampler();
  double sample_mhz();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ate
