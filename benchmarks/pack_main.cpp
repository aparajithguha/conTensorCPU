// ate-pack: can the BF16 weights be stored in fewer bits, with every value unchanged, and can they be
// unpacked fast enough to gain time?
//   ate-pack --check                  packing and kernel tests on made-up weights
//   ate-pack MODEL.gguf [threads...]  reads the file's BF16 weight matrices (changes nothing), packs
//                                     them in memory, verifies every value and times both ways
// Exit code 2: this CPU cannot run it.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "backends/cpu/bf16_pack.hpp"
#include "backends/cpu/gemv_bf16.hpp"

namespace {

float value(uint16_t h) {
  const uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// How many values of the packed form differ from the originals.
int64_t changed_values(const ate::PackedBf16 & p, const uint16_t * w) {
  std::vector<uint16_t> row(p.n_col);
  int64_t changed = 0;
  for (int64_t r = 0; r < p.n_row; ++r) {
    ate::bf16_unpack_row(p, r, row.data());
    for (int64_t c = 0; c < p.n_col; ++c) changed += row[c] != w[r * p.n_col + c];
  }
  return changed;
}

int check() {
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int cases = 0, bad = 0;
  double worst = 0.0;
  // kinds: ordinary weights; magnitudes spread over 2^-40..1 (many exceptions); any bit pattern at all
  for (int kind = 0; kind < 3; ++kind) {
    for (const int64_t cols : {1, 7, 31, 32, 33, 64, 511, 512, 2880, 2881, 4096}) {
      for (const int64_t rows : {1, 3, 4, 5, 9, 65}) {
        std::vector<uint16_t> w(cols * rows);
        for (auto & h : w) {
          float f = normal(rng) * 0.02f;
          if (kind == 1) f = std::ldexp(f, -static_cast<int>(rng() % 40));
          uint32_t bits;
          std::memcpy(&bits, &f, sizeof(bits));
          h = static_cast<uint16_t>(bits >> 16);
          if (kind == 2) h = static_cast<uint16_t>(rng());
          if (rng() % 97 == 0) h = static_cast<uint16_t>(rng() & 0x8000);  // +0 and -0
        }
        const ate::PackedBf16 p = ate::bf16_pack(w.data(), rows, cols);
        bad += changed_values(p, w.data()) != 0;
        ++cases;
        if (kind == 2) continue;  // infinities and NaNs: only the values are checked

        std::vector<float> x(p.n_block * ate::kPackBlock, 0.0f), y(rows + 1, -123.0f);
        for (int64_t c = 0; c < cols; ++c) x[c] = normal(rng);
        const int64_t cut = rows / 3;
        ate::bf16_packed_gemv(p, x.data(), y.data(), 0, cut);
        ate::bf16_packed_gemv(p, x.data(), y.data(), cut, rows);
        for (int64_t r = 0; r < rows; ++r) {
          double sum = 0.0, size = 0.0;
          for (int64_t c = 0; c < cols; ++c) {
            const double term = static_cast<double>(value(w[r * cols + c])) * x[c];
            sum += term, size += std::fabs(term);
          }
          const double error = size > 0 ? std::fabs(y[r] - sum) / size : std::fabs(y[r] - sum);
          worst = std::max(worst, error);
          bad += !(error <= 2e-6);
        }
        bad += y[rows] != -123.0f;  // nothing written past the range
      }
    }
  }
  std::printf("check: %d shapes, every value unchanged by packing, largest error against double precision %.2g  %s\n",
              cases, worst, bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}

// --- reading the weight matrices out of a GGUF file ---------------------------------------------

struct File {
  std::FILE * f = nullptr;
  ~File() {
    if (f) std::fclose(f);
  }
  bool read(void * to, size_t n) { return std::fread(to, 1, n, f) == n; }
  bool seek(uint64_t at) {
#ifdef _WIN32
    return _fseeki64(f, static_cast<long long>(at), SEEK_SET) == 0;
#else
    return fseeko(f, static_cast<off_t>(at), SEEK_SET) == 0;
#endif
  }
  uint64_t tell() {
#ifdef _WIN32
    return static_cast<uint64_t>(_ftelli64(f));
#else
    return static_cast<uint64_t>(ftello(f));
#endif
  }
};

[[noreturn]] void die(const char * why) {
  std::printf("FAILED: %s\n", why);
  std::exit(1);
}

template <class T>
T get(File & in) {
  T v;
  if (!in.read(&v, sizeof(v))) die("the file ends too early");
  return v;
}

std::string get_string(File & in) {
  const uint64_t n = get<uint64_t>(in);
  if (n > (1u << 24)) die("not a readable GGUF file (string too long)");
  std::string s(n, '\0');
  if (n && !in.read(s.data(), n)) die("the file ends too early");
  return s;
}

void skip_value(File & in, uint32_t type) {
  static const int size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (type == 8) {
    get_string(in);
  } else if (type == 9) {
    const uint32_t item = get<uint32_t>(in);
    const uint64_t n = get<uint64_t>(in);
    if (item < 13 && size[item]) {
      if (!in.seek(in.tell() + n * size[item])) die("seek failed");
    } else {
      for (uint64_t i = 0; i < n; ++i) skip_value(in, item);
    }
  } else {
    if (type >= 13) die("not a readable GGUF file (unknown value type)");
    if (!in.seek(in.tell() + size[type])) die("seek failed");
  }
}

struct Tensor {
  std::string name;
  int64_t n_col = 0, n_row = 0;
  uint64_t offset = 0;
};

// The 2-D BF16 weight matrices that are multiplied with every token.
std::vector<Tensor> matrices(File & in) {
  char magic[4];
  if (!in.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) die("not a GGUF file");
  if (get<uint32_t>(in) < 2) die("GGUF version too old");
  const uint64_t n_tensor = get<uint64_t>(in), n_kv = get<uint64_t>(in);
  if (n_tensor > 100000 || n_kv > 100000) die("not a readable GGUF file");
  uint64_t align = 32;
  for (uint64_t i = 0; i < n_kv; ++i) {
    const std::string key = get_string(in);
    const uint32_t type = get<uint32_t>(in);
    if (key == "general.alignment" && type == 4) {
      align = get<uint32_t>(in);
    } else {
      skip_value(in, type);
    }
  }
  if (align == 0) die("bad alignment");
  std::vector<Tensor> out;
  for (uint64_t i = 0; i < n_tensor; ++i) {
    Tensor t;
    t.name = get_string(in);
    const uint32_t n_dim = get<uint32_t>(in);
    if (n_dim > 4) die("bad tensor");
    uint64_t dim[4] = {1, 1, 1, 1};
    for (uint32_t d = 0; d < n_dim; ++d) dim[d] = get<uint64_t>(in);
    const uint32_t type = get<uint32_t>(in);
    t.offset = get<uint64_t>(in);
    t.n_col = static_cast<int64_t>(dim[0]), t.n_row = static_cast<int64_t>(dim[1]);
    const bool shared = t.name == "output.weight" || t.name.find(".attn_") != std::string::npos;
    if (type == 30 && n_dim == 2 && shared && t.n_col * t.n_row >= 65536) out.push_back(t);
  }
  const uint64_t data = (in.tell() + align - 1) / align * align;
  for (auto & t : out) t.offset += data;
  return out;
}

// --- timing -------------------------------------------------------------------------------------

struct Matrix {
  std::vector<uint16_t> plain;
  ate::PackedBf16 packed;
  std::vector<float> x, y_plain, y_packed;
};

struct Job {
  Matrix * m;
  int64_t begin, end;
};

// Milliseconds to do all the jobs once on n_thread threads, which claim them one by one.
double run(const std::vector<Job> & jobs, bool packed, int n_thread) {
  std::atomic<size_t> next{0};
  auto work = [&] {
    for (size_t i = next++; i < jobs.size(); i = next++) {
      Matrix & m = *jobs[i].m;
      if (packed) {
        ate::bf16_packed_gemv(m.packed, m.x.data(), m.y_packed.data(), jobs[i].begin, jobs[i].end);
      } else {
        ate::gemv_bf16(m.plain.data(), m.packed.n_col, m.x.data(), m.y_plain.data(), m.packed.n_col, jobs[i].begin, jobs[i].end);
      }
    }
  };
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> threads;
  for (int t = 1; t < n_thread; ++t) threads.emplace_back(work);
  work();
  for (auto & t : threads) t.join();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int model(const char * path, const std::vector<int> & thread_counts) {
  File in;
  in.f = std::fopen(path, "rb");
  if (!in.f) die("cannot open the model file");
  const std::vector<Tensor> tensors = matrices(in);
  if (tensors.empty()) die("this file has no BF16 weight matrices");

  const char * group_name[2] = {"final word table", "attention weights"};
  std::vector<std::unique_ptr<Matrix>> all;
  std::vector<Job> jobs[2];
  double values[2] = {}, stored[2] = {}, packed[2] = {};
  int64_t exceptions[2] = {}, changed[2] = {};
  std::mt19937 rng(1);
  std::normal_distribution<float> normal(0.0f, 1.0f);

  std::printf("Reading, packing and checking %zu weight tables. This takes a few minutes.\n", tensors.size());
  std::fflush(stdout);
  for (const Tensor & t : tensors) {
    const int g = t.name == "output.weight" ? 0 : 1;
    auto m = std::make_unique<Matrix>();
    m->plain.resize(static_cast<size_t>(t.n_col) * t.n_row);
    if (!in.seek(t.offset) || !in.read(m->plain.data(), m->plain.size() * 2)) die("could not read a weight table");
    m->packed = ate::bf16_pack(m->plain.data(), t.n_row, t.n_col);
    changed[g] += changed_values(m->packed, m->plain.data());
    values[g] += static_cast<double>(m->plain.size());
    stored[g] += static_cast<double>(m->plain.size()) * 2;
    packed[g] += static_cast<double>(m->packed.bytes());
    exceptions[g] += static_cast<int64_t>(m->packed.exc_col.size());
    m->x.assign(m->packed.n_block * ate::kPackBlock, 0.0f);
    for (int64_t c = 0; c < t.n_col; ++c) m->x[c] = normal(rng);
    m->y_plain.assign(t.n_row, 0.0f);
    m->y_packed.assign(t.n_row, 0.0f);
    const int64_t chunk = std::max<int64_t>(4, (65536 / t.n_col) & ~int64_t{3});
    for (int64_t r = 0; r < t.n_row; r += chunk) jobs[g].push_back({m.get(), r, std::min(r + chunk, t.n_row)});
    all.push_back(std::move(m));
  }

  std::printf("\n  %-18s %10s %10s %6s %11s %s\n", "part", "stored GB", "packed GB", "size", "exceptions", "values changed");
  for (int g = 0; g < 2; ++g) {
    if (stored[g] == 0) continue;
    std::printf("  %-18s %10.3f %10.3f %5.0f%% %10.3f%% %lld of %.0f million\n", group_name[g], stored[g] / 1e9,
                packed[g] / 1e9, 100.0 * packed[g] / stored[g], 100.0 * exceptions[g] / values[g],
                static_cast<long long>(changed[g]), values[g] / 1e6);
  }

  std::printf("\n  Time for one word's share of this math (middle of 9 runs):\n");
  std::printf("  %-8s %-18s %10s %10s %10s\n", "threads", "part", "stored ms", "packed ms", "saved ms");
  for (const int n_thread : thread_counts) {
    double total[2] = {};
    for (int g = 0; g < 2; ++g) {
      if (jobs[g].empty()) continue;
      double ms[2];
      for (int way = 0; way < 2; ++way) {
        run(jobs[g], way == 1, n_thread);  // warm-up
        std::vector<double> times;
        for (int i = 0; i < 9; ++i) times.push_back(run(jobs[g], way == 1, n_thread));
        std::sort(times.begin(), times.end());
        ms[way] = times[4];
        total[way] += ms[way];
      }
      std::printf("  %-8d %-18s %10.1f %10.1f %10.1f\n", n_thread, group_name[g], ms[0], ms[1], ms[0] - ms[1]);
    }
    std::printf("  %-8d %-18s %10.1f %10.1f %10.1f\n", n_thread, "both", total[0], total[1], total[0] - total[1]);
    std::fflush(stdout);
  }

  // the two ways must give the same results, up to the order in which the additions are done
  double largest = 0.0, gap = 0.0;
  for (const auto & m : all) {
    for (size_t r = 0; r < m->y_plain.size(); ++r) {
      largest = std::max(largest, static_cast<double>(std::fabs(m->y_plain[r])));
      gap = std::max(gap, static_cast<double>(std::fabs(m->y_plain[r] - m->y_packed[r])));
    }
  }
  const bool ok = changed[0] + changed[1] == 0 && gap <= 1e-4 * largest;
  std::printf("\n  Largest difference between the two results: %.2g (largest result %.3g)\n", gap, largest);
  std::printf("  %s\n", ok ? "Every value is unchanged and the results agree." : "FAILED: packing changed something.");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv) {
  if (!ate::bf16_pack_supported() || !ate::gemv_bf16_supported()) {
    std::printf("skipped: no AVX2/FMA\n");
    return 2;
  }
  if (argc < 2) {
    std::printf("usage: ate-pack --check | ate-pack MODEL.gguf [threads...]\n");
    return 1;
  }
  if (std::strcmp(argv[1], "--check") == 0) return check();
  std::vector<int> thread_counts;
  for (int i = 2; i < argc; ++i) thread_counts.push_back(std::clamp(std::atoi(argv[i]), 1, 256));
  if (thread_counts.empty()) thread_counts = {4, 8};
  return model(argv[1], thread_counts);
}
