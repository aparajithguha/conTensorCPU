// Shared types: options, errors, cancellation, timed parallel runs, result rows.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/json.hpp"

namespace ate {

enum ExitCode { kOk = 0, kRuntimeError = 1, kUsageError = 2, kUnavailable = 3, kCancelled = 130 };

struct UsageError : std::runtime_error { using std::runtime_error::runtime_error; };
struct Unavailable : std::runtime_error { using std::runtime_error::runtime_error; };
struct Cancelled : std::runtime_error { Cancelled() : std::runtime_error("cancelled") {} };

extern std::atomic<bool> g_cancel;
void throw_if_cancelled();

struct Options {
  std::vector<int> threads;       // empty = 1,2,3,4,6,8 limited to the machine
  double seconds = 1.0;           // per measurement
  int repeat = 3;                 // samples per measurement
  uint64_t memory_mb = 0;         // 0 = automatic
  std::string backend = "auto";   // cpu kernels: auto, avx2, neon, portable
  std::vector<std::string> dirs;  // storage test directories
  uint64_t file_mb = 1024;        // storage test file size
  double sustained_seconds = 120; // profile only
  std::string workloads;          // manifest folder; empty = ./workloads
  std::string program_dir;        // where the program is, for that fallback
  std::string profile;            // estimate: saved hardware profile
  std::string tensor;             // estimate: saved tensor benchmark (optional)
  int context = 4096;             // estimate: tokens already in the conversation
  double target = 20;             // estimate: tokens per second wanted
};

double now_seconds();
void progress(const std::string& message);  // to stderr, never mixed into results

// Runs `chunk(thread_index)` repeatedly on each thread for `seconds`.
// `chunk` returns the units of work it did. Returns units per second.
double timed_rate(int threads, double seconds, const std::function<double(int)>& chunk);

// Repeats a measurement and returns a result row with median, min and max.
Json measure(const std::string& section, const std::string& test, const std::string& unit,
             int threads, uint64_t size_bytes, const std::string& backend, int repeat,
             const std::function<double()>& sample);

std::vector<int> thread_list(const Options& opt);
std::string utc_timestamp();
// UTF-8 text to a path (correct for non-ASCII Windows folder names).
inline std::filesystem::path fs_path(const std::string& s) {
  return std::filesystem::path(std::u8string(s.begin(), s.end()));
}
Json build_info();

// 64-byte aligned buffer (also used with 4096 alignment for unbuffered I/O).
class AlignedBuf {
 public:
  explicit AlignedBuf(size_t bytes, size_t alignment = 64);
  ~AlignedBuf();
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
  uint8_t* data() { return data_; }
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  uint8_t* data_;
  size_t size_;
  size_t alignment_;
};

struct Rng {  // xorshift64*, deterministic across platforms
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
  uint64_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
  }
};

}  // namespace ate
