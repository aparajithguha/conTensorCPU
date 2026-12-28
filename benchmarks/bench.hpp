// Phase 0 microbenchmarks. Each appends result rows (see util.hpp) to `rows` as
// it goes, so finished measurements survive a cancel or a later failure.
#pragma once
#include "core/json.hpp"
#include "core/util.hpp"

namespace ate {

void bench_cpu(const Options& opt, Json& rows);
void bench_memory(const Options& opt, Json& rows);
void bench_storage(const Options& opt, Json& rows);  // needs opt.dirs
void bench_gpu(const Options& opt, Json& rows);      // throws Unavailable without an OpenCL GPU

// Long 4-bit kernel run sampled over time, to expose thermal slowdown.
void bench_sustained(const Options& opt, Json& rows);

Json opencl_probe();
Json vulkan_probe();

}  // namespace ate
