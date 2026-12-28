#include "core/util.hpp"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <new>
#include <thread>

namespace ate {

std::atomic<bool> g_cancel{false};

void throw_if_cancelled() {
  if (g_cancel.load()) throw Cancelled();
}

double now_seconds() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void progress(const std::string& message) { std::fprintf(stderr, "[ate] %s\n", message.c_str()); }

double timed_rate(int threads, double seconds, const std::function<double(int)>& chunk) {
  std::vector<double> units(static_cast<size_t>(threads), 0.0);
  std::vector<double> finished(static_cast<size_t>(threads), 0.0);
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::atomic<double> start{0.0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      ready.fetch_add(1);
      while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
      const double deadline = start.load() + seconds;
      double total = 0;
      do {
        total += chunk(t);
      } while (now_seconds() < deadline && !g_cancel.load());
      units[static_cast<size_t>(t)] = total;
      finished[static_cast<size_t>(t)] = now_seconds();
    });
  }
  while (ready.load() != threads) std::this_thread::yield();
  start.store(now_seconds());
  go.store(true, std::memory_order_release);
  for (auto& th : pool) th.join();
  throw_if_cancelled();
  double total = 0, last = start.load();
  for (int t = 0; t < threads; ++t) {
    total += units[static_cast<size_t>(t)];
    last = std::max(last, finished[static_cast<size_t>(t)]);
  }
  const double elapsed = last - start.load();
  return elapsed > 0 ? total / elapsed : 0;
}

Json measure(const std::string& section, const std::string& test, const std::string& unit,
             int threads, uint64_t size_bytes, const std::string& backend, int repeat,
             const std::function<double()>& sample) {
  std::vector<double> v;
  for (int i = 0; i < repeat; ++i) {
    throw_if_cancelled();
    v.push_back(sample());
  }
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  const double median = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  Json row = Json::object();
  row.set("section", section).set("test", test).set("backend", backend);
  row.set("threads", threads).set("size_bytes", size_bytes).set("unit", unit);
  row.set("median", median).set("min", v.front()).set("max", v.back()).set("samples", static_cast<int>(n));
  return row;
}

std::vector<int> thread_list(const Options& opt) {
  if (!opt.threads.empty()) return opt.threads;
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  std::vector<int> out;
  for (int t : {1, 2, 3, 4, 6, 8})
    if (t <= hw) out.push_back(t);
  return out;
}

std::string utc_timestamp() {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
#ifdef _WIN32
  gmtime_s(&tm, &t);
#else
  gmtime_r(&t, &tm);
#endif
  char buf[32];
  std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buf;
}

Json build_info() {
  Json b = Json::object();
  b.set("version", ATE_VERSION).set("compiler", ATE_COMPILER).set("flags", ATE_CXX_FLAGS).set("config", ATE_CONFIG);
  b.set("ggml_version", ggml_version()).set("ggml_commit", ggml_commit());
  return b;
}

AlignedBuf::AlignedBuf(size_t bytes, size_t alignment) : size_(bytes), alignment_(alignment) {
  data_ = static_cast<uint8_t*>(::operator new(bytes ? bytes : 1, std::align_val_t(alignment)));
}

AlignedBuf::~AlignedBuf() { ::operator delete(data_, std::align_val_t(alignment_)); }

}  // namespace ate
