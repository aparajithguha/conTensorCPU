#include <algorithm>
#include <memory>
#include <thread>
#include <vector>

#include "benchmarks/bench.hpp"
#include "benchmarks/kernels.hpp"
#include "hardware/scan.hpp"

namespace ate {

static std::atomic<int64_t> g_sink{0};

static void fill_i8(int8_t* p, size_t n, uint64_t seed) {
  Rng rng(seed);
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
}

// Weight buffer for the 4-bit probe, sized within the memory budget.
struct Q4Workload {
  std::unique_ptr<AlignedBuf> weights;
  std::vector<int8_t> x;
  size_t rows = 0;

  explicit Q4Workload(const Options& opt) {
    const uint64_t avail = available_ram_bytes();
    uint64_t mb = opt.memory_mb ? opt.memory_mb
                                : std::min<uint64_t>(1024, std::max<uint64_t>(64, avail / (4 << 20)));
    if (avail && mb * (1ull << 20) > avail / 2)
      throw UsageError("--memory-mb " + std::to_string(mb) + " exceeds half of the available RAM");
    const size_t bytes = static_cast<size_t>(mb) << 20;
    rows = bytes / kQ4RowBytes;
    weights = std::make_unique<AlignedBuf>(rows * kQ4RowBytes);
    Rng rng(4);
    uint64_t* w = reinterpret_cast<uint64_t*>(weights->data());
    for (size_t i = 0; i < weights->size() / 8; ++i) w[i] = rng.next();
    x.resize(2 * kQ4RowBytes);
    fill_i8(x.data(), x.size(), 5);
  }

  // Weight bytes processed per second with `threads` threads, each on its own slice.
  double rate(Backend b, int threads, double seconds) const {
    const size_t per = rows / static_cast<size_t>(threads);
    const size_t step = std::min<size_t>(per, 2048);  // 4 MB between deadline checks
    std::vector<size_t> pos(static_cast<size_t>(threads), 0);
    return timed_rate(threads, seconds, [&](int t) {
      size_t& at = pos[static_cast<size_t>(t)];
      if (at >= per) at = 0;
      const size_t n = std::min(step, per - at);
      const size_t first = static_cast<size_t>(t) * per + at;
      g_sink += q4_rows(b, weights->data() + first * kQ4RowBytes, x.data(), n);
      at += n;
      return static_cast<double>(n * kQ4RowBytes);
    });
  }
};

void bench_cpu(const Options& opt, Json& rows) {
  const Backend b = resolve_backend(opt.backend);
  const std::string name = backend_name(b);

  for (int t : thread_list(opt)) {
    progress("cpu: f32 multiply-add, " + std::to_string(t) + " thread(s)");
    rows.push(measure("cpu", "f32_fma", "GFLOP/s", t, 0, name, opt.repeat, [&] {
      const uint64_t iters = 20000;
      volatile float mul = 0.999f, add = 0.001f;
      return timed_rate(t, opt.seconds, [&](int) {
               g_sink += static_cast<int64_t>(fma_chains(b, iters, mul, add));
               return static_cast<double>(iters) * fma_flops_per_iter(b);
             }) / 1e9;
    }));
  }

  constexpr size_t kDot = 16384;  // two vectors fit in L1
  for (int t : thread_list(opt)) {
    progress("cpu: int8 dot in cache, " + std::to_string(t) + " thread(s)");
    std::vector<std::vector<int8_t>> a(static_cast<size_t>(t)), x(static_cast<size_t>(t));
    for (int i = 0; i < t; ++i) {
      a[static_cast<size_t>(i)].resize(kDot);
      x[static_cast<size_t>(i)].resize(kDot);
      fill_i8(a[static_cast<size_t>(i)].data(), kDot, 100 + static_cast<uint64_t>(i));
      fill_i8(x[static_cast<size_t>(i)].data(), kDot, 200 + static_cast<uint64_t>(i));
    }
    rows.push(measure("cpu", "int8_dot_in_cache", "GMAC/s", t, 2 * kDot, name, opt.repeat, [&] {
      return timed_rate(t, opt.seconds, [&](int i) {
               int64_t local = 0;
               for (int k = 0; k < 64; ++k)
                 local += dot_i8(b, a[static_cast<size_t>(i)].data(), x[static_cast<size_t>(i)].data(), kDot);
               g_sink += local;
               return 64.0 * kDot;
             }) / 1e9;
    }));
  }

  progress("cpu: preparing 4-bit weight buffer");
  const Q4Workload q4(opt);
  for (int t : thread_list(opt)) {
    progress("cpu: 4-bit weights from RAM, " + std::to_string(t) + " thread(s)");
    rows.push(measure("cpu", "q4_probe_from_ram", "GB/s of weights", t, q4.weights->size(), name,
                      opt.repeat, [&] { return q4.rate(b, t, opt.seconds) / 1e9; }));
  }
}

void bench_sustained(const Options& opt, Json& rows) {
  const Backend b = resolve_backend(opt.backend);
  const std::vector<int> list = thread_list(opt);
  const int threads = list.empty() ? 1 : *std::max_element(list.begin(), list.end());
  const Q4Workload q4(opt);
  const double window = std::min(10.0, std::max(0.2, opt.sustained_seconds / 12));
  FreqSampler freq;
  const double start = now_seconds();
  while (now_seconds() - start < opt.sustained_seconds) {
    throw_if_cancelled();
    freq.sample_mhz();  // reset the averaging window
    const double gbs = q4.rate(b, threads, window) / 1e9;
    const double mhz = freq.sample_mhz();
    const double elapsed = now_seconds() - start;
    progress("sustained: " + std::to_string(static_cast<int>(elapsed)) + " s");
    Json row = Json::object();
    row.set("section", "sustained").set("test", "q4_probe_over_time").set("backend", backend_name(b));
    row.set("threads", threads).set("size_bytes", q4.weights->size()).set("unit", "GB/s of weights");
    row.set("median", gbs).set("min", gbs).set("max", gbs).set("samples", 1);
    row.set("elapsed_s", elapsed);
    if (mhz > 0) row.set("effective_mhz", mhz);
    rows.push(row);
  }
}

}  // namespace ate
