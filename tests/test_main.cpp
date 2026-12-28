// Correctness checks: every optimised kernel against its plain reference.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <stdexcept>
#include <vector>

#include "benchmarks/kernels.hpp"
#include "core/json.hpp"
#include "core/util.hpp"
#include "planner/estimate.hpp"
#include "planner/workload.hpp"

using namespace ate;

static int failures = 0;
#define CHECK(cond)                                                  \
  do {                                                               \
    if (!(cond)) {                                                   \
      std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);   \
      ++failures;                                                    \
    }                                                                \
  } while (0)

static std::vector<int8_t> random_i8(size_t n, uint64_t seed) {
  Rng rng(seed);
  std::vector<int8_t> v(n);
  for (auto& x : v) x = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
  return v;
}

// A model small enough to cost by hand, stored as f32 so bytes = 4 x weights.
static std::string tiny_workload(const std::string& key = "", const std::string& value = "") {
  Json w = Json::parse(R"({"name":"tiny","source":"test","hidden":256,"vocab":1024,"tied_output":false,
    "full_layers":1,"sliding_layers":0,"linear_layers":0,"experts":16,"active_experts":2,
    "expert_intermediate":256,"shared_intermediate":0,"gated_mlp":false,"heads":4,"kv_heads":2,"head_dim":64,
    "global_kv_heads":2,"global_head_dim":64,"shared_kv":false,"global_shared_kv":false,"sliding_window":0,
    "attention_budget":0,"max_context":1000,"indexer_heads":0,"indexer_kv_heads":0,"indexer_head_dim":0,
    "linear_key_heads":0,"linear_key_dim":0,"linear_value_heads":0,"linear_value_dim":0,
    "ngram_reads_per_token":10,"ngram_table_bytes":0,"draft_layers":0,"expert_format":"f32",
    "other_format":"f32","published_total":1e6,"published_active":1e5,"published_file_bytes":0})");
  if (!key.empty()) w.set(key, Json::parse(value));
  return w.dump();
}

static void put(const std::filesystem::path& p, const std::string& text) {
  std::ofstream(p, std::ios::binary) << text;
}

static double value_of(const Json& rows, const std::string& test) {
  for (const Json& r : rows.items())
    if (r.get("test").str() == test) return r.get("median").number();
  return -1;
}

static std::string report(const std::string& cpu, const std::string& results) {
  return R"({"tool":"ate","status":"complete","hardware":{"cpu":{"model":")" + cpu +
         R"("},"memory":{"total_bytes":64e9}},"results":[)" + results + "]}";
}

// The cost model against the same sums done by hand.
static void estimator_checks() {
  const auto dir = std::filesystem::temp_directory_path() / "ate_estimator_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "shapes");
  put(dir / "shapes" / "tiny.json", tiny_workload());

  // 1 GB/s weights, very fast compute, two drives of which the quicker counts.
  put(dir / "profile.json", report("test cpu", R"(
    {"test":"q4_probe_from_ram","unit":"GB/s of weights","median":1},
    {"test":"int8_dot_in_cache","unit":"GMAC/s","median":1000},
    {"test":"random_read_4k_p50_latency","unit":"us","median":5000},
    {"test":"random_read_4k_p50_latency","unit":"us","median":100})"));
  // Options carry UTF-8, which is not what path::string() gives on Windows.
  auto utf8 = [](const std::filesystem::path& p) {
    const auto u = p.u8string();
    return std::string(u.begin(), u.end());
  };
  Options opt;
  opt.workloads = utf8(dir / "shapes");
  opt.profile = utf8(dir / "profile.json");
  opt.context = 0;

  // Bytes for one token: 2 experts of 2 x 256 x 256 weights, a 256 x 16 router,
  // attention q, k, v, o, and a 1024 x 256 output head, 4 bytes each.
  const double experts = 2 * 2 * 256 * 256 * 4.0, router = 256 * 16 * 4.0;
  const double attention = (256.0 * 4 * 64 * 2 + 256.0 * 2 * 64 * 2) * 4, output = 1024 * 256 * 4.0;
  const double lookups_ms = 10 * 100 / 1000.0;
  const double by_hand = (experts + router + attention + output) / 1e9 * 1000 + lookups_ms;
  Json rows = Json::array();
  estimate(opt, rows);
  const double plain = value_of(rows, "tokens_per_second_plain");
  CHECK(std::fabs(plain - 1000 / by_hand) < 1e-6 * plain);

  // A measured expert layer twice as slow as modelled doubles that part only.
  const double layer_ms = (experts + router) / 1e9 * 1000;
  const std::string measured = R"({"test":"matmul_b1","backend":"q4_k","unit":"GB/s of weights","median":1},
    {"test":"matmul_b8","backend":"q4_k","unit":"GMAC/s","median":1000},
    {"test":"moe_layer_b1:tiny","experts_in_test":16,"unit":"ms","median":)" +
                               Json(2 * layer_ms).dump() + "}";
  put(dir / "tensor.json", report("test cpu", measured));
  opt.tensor = utf8(dir / "tensor.json");
  rows = Json::array();
  estimate(opt, rows);
  const double calibrated = value_of(rows, "tokens_per_second_plain");
  CHECK(std::fabs(calibrated - 1000 / (by_hand + layer_ms)) < 1e-6 * calibrated);

  // A rate faster than RAM came from a cache: it must not raise the estimate.
  std::string cached = measured;
  const std::string slow = R"("test":"matmul_b1","backend":"q4_k","unit":"GB/s of weights","median":1})";
  cached.replace(cached.find(slow), slow.size(),
                 R"("test":"matmul_b1","backend":"q4_k","unit":"GB/s of weights","median":50})");
  put(dir / "tensor.json", report("test cpu", cached));
  rows = Json::array();
  estimate(opt, rows);
  CHECK(std::fabs(value_of(rows, "tokens_per_second_plain") - calibrated) < 1e-6 * calibrated);

  // A state update that was slower than memory alone is charged as measured.
  Json shape = Json::parse(tiny_workload("linear_layers", "1"));
  for (const char* key : {"linear_key_heads", "linear_key_dim", "linear_value_heads", "linear_value_dim"})
    shape.set(key, 32);
  put(dir / "shapes" / "tiny.json", shape.dump());
  put(dir / "tensor.json", report("test cpu", measured));
  rows = Json::array();
  estimate(opt, rows);
  const double before = 1000 / value_of(rows, "tokens_per_second_plain");
  const double state = value_of(rows, "ms_per_token:recurrent state");
  put(dir / "tensor.json",
      report("test cpu", measured + R"(,{"test":"recurrent_state_update:tiny","unit":"ms","median":500})"));
  rows = Json::array();
  estimate(opt, rows);
  const double after = 1000 / value_of(rows, "tokens_per_second_plain");
  CHECK(state > 0 && std::fabs(after - (before - state + 500)) < 1e-6 * after);
  put(dir / "shapes" / "tiny.json", tiny_workload());
  put(dir / "tensor.json", report("test cpu", measured));

  auto refused = [&](const Options& o) {
    Json r = Json::array();
    try {
      estimate(o, r);
    } catch (const UsageError&) {
      return true;
    }
    return false;
  };
  put(dir / "other.json", report("another cpu", measured));
  Options other = opt;
  other.tensor = utf8(dir / "other.json");
  CHECK(refused(other));  // different machines
  other.tensor = opt.profile;
  CHECK(refused(other));  // not a tensor benchmark

  // Shapes that would crash ggml or mean nothing are refused on loading.
  const std::pair<const char*, const char*> bad[] = {
      {"experts", "2.5"},      {"kv_heads", "0"},          {"global_kv_heads", "3"},
      {"hidden", "1000"},      {"expert_intermediate", "100"}, {"vocab", "10"},
      {"linear_layers", "1"},  {"active_experts", "17"},   {"other_format", "\"zzz\""},
      {"max_context", "0"},    {"full_layers", "0"}};
  for (const auto& [key, value] : bad) {
    put(dir / "shapes" / "tiny.json", tiny_workload(key, value));
    bool threw = false;
    try {
      load_workloads(opt);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) std::fprintf(stderr, "accepted bad %s=%s\n", key, value);
    CHECK(threw);
  }
  std::filesystem::remove_all(dir);
}

int main() {
  const Backend best = resolve_backend("auto");
  std::printf("testing backend: %s\n", backend_name(best));

  // int8 dot: random data, and the extreme values that could saturate.
  for (size_t n : {size_t{32}, size_t{64}, size_t{4096}, size_t{65536 + 64}, size_t{1} << 20}) {
    const auto a = random_i8(n, n), x = random_i8(n, n + 1);
    CHECK(dot_i8(best, a.data(), x.data(), n) == dot_i8_reference(a.data(), x.data(), n));
    for (int va : {-127, 127})
      for (int vx : {-127, 127}) {
        const std::vector<int8_t> ea(n, static_cast<int8_t>(va)), ex(n, static_cast<int8_t>(vx));
        CHECK(dot_i8(best, ea.data(), ex.data(), n) == static_cast<int64_t>(n) * va * vx);
      }
  }

  // 4-bit rows: random bytes (all nibble values), then both extremes.
  {
    constexpr size_t rows = 37;
    std::vector<uint8_t> w(rows * kQ4RowBytes);
    Rng rng(9);
    for (auto& b : w) b = static_cast<uint8_t>(rng.next());
    const auto x = random_i8(2 * kQ4RowBytes, 3);
    CHECK(q4_rows(best, w.data(), x.data(), rows) == q4_rows_reference(w.data(), x.data(), rows));
    for (uint8_t fill : {uint8_t{0x00}, uint8_t{0xFF}, uint8_t{0x0F}, uint8_t{0xF0}})
      for (int vx : {-127, 127}) {
        const std::vector<uint8_t> ew(rows * kQ4RowBytes, fill);
        const std::vector<int8_t> ex(2 * kQ4RowBytes, static_cast<int8_t>(vx));
        CHECK(q4_rows(best, ew.data(), ex.data(), rows) == q4_rows_reference(ew.data(), ex.data(), rows));
      }
  }

  // Multiply-add chains against the same recurrence computed here.
  {
    const uint64_t iters = 1000;
    const float mul = 0.999f, add = 0.001f;
    const int chains = fma_chain_count(best);
    const int lanes = static_cast<int>(fma_flops_per_iter(best) / (2 * chains));
    double expected = 0;
    for (int c = 0; c < chains; ++c) {
      float v = static_cast<float>(c) * 0.01f;
      for (uint64_t k = 0; k < iters; ++k) v = best == Backend::Portable ? v * mul + add : v + mul * add;
      expected += static_cast<double>(v) * lanes;
    }
    const double got = fma_chains(best, iters, mul, add);
    CHECK(std::fabs(got - expected) <= 1e-3 * std::fabs(expected));
  }

  // Read kernel.
  {
    std::vector<uint64_t> words(4096);
    Rng rng(21);
    uint64_t expected = 0;
    for (auto& v : words) expected += (v = rng.next());
    CHECK(read_sum(best, reinterpret_cast<const uint8_t*>(words.data()), words.size() * 8) == expected);
  }

  // JSON round trip and rejection of bad input.
  {
    Json o = Json::object();
    o.set("s", "a\"b\\c\n\x01").set("n", 1.5).set("big", uint64_t{34359738368ULL}).set("t", true);
    Json arr = Json::array();
    arr.push(1).push(Json());
    o.set("a", arr);
    const Json back = Json::parse(o.dump());
    CHECK(back.dump() == o.dump());
    CHECK(back.get("s").str() == "a\"b\\c\n\x01");
    CHECK(back.get("big").number() == 34359738368.0);
    for (const char* bad : {"{", "[1,]", "{\"a\" 1}", "1 2", ""}) {
      bool threw = false;
      try {
        Json::parse(bad);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw);
    }
  }

  estimator_checks();

  std::printf(failures ? "%d check(s) failed\n" : "all checks passed\n", failures);
  return failures ? 1 : 0;
}
