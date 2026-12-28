#include <algorithm>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "benchmarks/bench.hpp"
#include "benchmarks/kernels.hpp"
#include "hardware/scan.hpp"

namespace ate {

static std::atomic<uint64_t> g_mem_sink{0};

enum class MemOp { Read, ReadPrefetch, Write, Copy, Triad };

// Bytes moved per second. Each thread owns a private slice of `total` bytes.
static double bandwidth(MemOp op, Backend b, int threads, size_t total, double seconds) {
  const int arrays = op == MemOp::Triad ? 3 : op == MemOp::Copy ? 2 : 1;
  const size_t per_array = std::max<size_t>(4096, total / static_cast<size_t>(arrays * threads)) & ~size_t{127};
  std::vector<std::unique_ptr<AlignedBuf>> buf(static_cast<size_t>(threads * arrays));
  // First touch from the worker that will use the pages.
  for (auto& p : buf) p = std::make_unique<AlignedBuf>(per_array);
  std::vector<std::thread> init;
  for (int t = 0; t < threads; ++t)
    init.emplace_back([&, t] {
      for (int a = 0; a < arrays; ++a) {
        auto& p = buf[static_cast<size_t>(t * arrays + a)];
        float* f = reinterpret_cast<float*>(p->data());
        for (size_t i = 0; i < per_array / 4; ++i) f[i] = 1.0f;
      }
    });
  for (auto& th : init) th.join();

  const size_t chunk = std::min<size_t>(per_array, 4u << 20);
  const size_t inner = std::max<size_t>(1, (1u << 20) / chunk);  // small sets: repeat
  std::vector<size_t> pos(static_cast<size_t>(threads), 0);
  return timed_rate(threads, seconds, [&](int t) {
    size_t& at = pos[static_cast<size_t>(t)];
    if (at + chunk > per_array) at = 0;
    uint8_t* a = buf[static_cast<size_t>(t * arrays)]->data() + at;
    double moved = 0;
    for (size_t k = 0; k < inner; ++k) {
      switch (op) {
        case MemOp::Read:
          g_mem_sink += read_sum(b, a, chunk & ~size_t{127});
          moved += static_cast<double>(chunk);
          break;
        case MemOp::ReadPrefetch:
          g_mem_sink += read_sum_prefetch(b, a, chunk & ~size_t{127});
          moved += static_cast<double>(chunk);
          break;
        case MemOp::Write:
          std::memset(a, static_cast<int>(k & 0xFF), chunk);
          moved += static_cast<double>(chunk);
          break;
        case MemOp::Copy:
          std::memcpy(buf[static_cast<size_t>(t * arrays + 1)]->data() + at, a, chunk);
          moved += 2.0 * static_cast<double>(chunk);
          break;
        case MemOp::Triad: {
          float* x = reinterpret_cast<float*>(a);
          const float* y = reinterpret_cast<const float*>(buf[static_cast<size_t>(t * arrays + 1)]->data() + at);
          const float* z = reinterpret_cast<const float*>(buf[static_cast<size_t>(t * arrays + 2)]->data() + at);
          for (size_t i = 0; i < chunk / 4; ++i) x[i] = y[i] + 0.5f * z[i];
          moved += 3.0 * static_cast<double>(chunk);
          break;
        }
      }
    }
    // Read something back so stores cannot be treated as dead.
    g_mem_sink += a[chunk - 1];
    if (op == MemOp::Copy) g_mem_sink += buf[static_cast<size_t>(t * arrays + 1)]->data()[at + chunk - 1];
    at += chunk;
    return moved;
  });
}

// Nanoseconds per dependent load over a random single cycle of cache lines.
static double latency_ns(size_t bytes, double seconds) {
  constexpr size_t kStride = 64 / sizeof(uint64_t);
  const size_t lines = std::max<size_t>(16, bytes / 64);
  AlignedBuf buf(lines * 64);
  uint64_t* p = reinterpret_cast<uint64_t*>(buf.data());
  std::vector<uint32_t> order(lines);
  for (size_t i = 0; i < lines; ++i) order[i] = static_cast<uint32_t>(i);
  Rng rng(11);
  for (size_t i = lines - 1; i > 0; --i) std::swap(order[i], order[rng.next() % (i + 1)]);
  for (size_t i = 0; i < lines; ++i) p[order[i] * kStride] = order[(i + 1) % lines] * kStride;
  uint64_t at = order[0] * kStride;
  const double rate = timed_rate(1, seconds, [&](int) {
    for (int i = 0; i < 100000; ++i) at = p[at];
    return 100000.0;
  });
  g_mem_sink += at;
  return rate > 0 ? 1e9 / rate : 0;
}

void bench_memory(const Options& opt, Json& rows) {
  const Backend b = resolve_backend(opt.backend);
  const uint64_t avail = available_ram_bytes();
  uint64_t mb = opt.memory_mb ? opt.memory_mb
                              : std::min<uint64_t>(1024, std::max<uint64_t>(64, avail / (4 << 20)));
  if (avail && mb * (1ull << 20) > avail / 2)
    throw UsageError("--memory-mb " + std::to_string(mb) + " exceeds half of the available RAM");
  const size_t total = static_cast<size_t>(mb) << 20;

  const std::pair<MemOp, const char*> ops[] = {
      {MemOp::Read, "read"},
      {MemOp::ReadPrefetch, "read_prefetch"},
      {MemOp::Write, "write"},
      {MemOp::Copy, "copy"},
      {MemOp::Triad, "triad"}};
  for (const auto& op : ops) {
    for (int t : thread_list(opt)) {
      progress(std::string("memory: ") + op.second + ", " + std::to_string(t) + " thread(s)");
      const bool own_kernel = op.first == MemOp::Read || op.first == MemOp::ReadPrefetch;
      if (op.first == MemOp::ReadPrefetch && b != Backend::Avx2) continue;  // no separate kernel
      const std::string backend = own_kernel ? backend_name(b) : "compiler";
      rows.push(measure("memory", op.second, "GB/s", t, total, backend, opt.repeat,
                        [&] { return bandwidth(op.first, b, t, total, opt.seconds) / 1e9; }));
    }
  }

  std::vector<size_t> sizes;
  for (size_t s : {size_t{32} << 10, size_t{256} << 10, size_t{4} << 20, size_t{32} << 20, size_t{256} << 20})
    if (s < total) sizes.push_back(s);
  sizes.push_back(total);
  for (size_t s : sizes) {
    progress("memory: working set " + std::to_string(s >> 10) + " KiB");
    // One thread, so the set size maps directly onto the cache hierarchy.
    rows.push(measure("memory", "read_working_set", "GB/s", 1, s, backend_name(b), opt.repeat,
                      [&] { return bandwidth(MemOp::Read, b, 1, s, opt.seconds) / 1e9; }));
    rows.push(measure("memory", "latency_random", "ns", 1, s, "portable", opt.repeat,
                      [&] { return latency_ns(s, opt.seconds); }));
  }
}

}  // namespace ate
