// `ate benchmark tensor`: ggml baseline on weights too large for the CPU cache,
// at the shapes the workload manifests give. Synthetic weights; no model.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backends/cpu/ggml_cpu.hpp"
#include "backends/cpu/tensor.hpp"
#include "core/synthetic.hpp"
#include "hardware/scan.hpp"
#include "planner/workload.hpp"

namespace ate {

namespace {

// Fills a large tensor by repeating one quantized block of rows. Timing does not
// depend on the values, and quantizing gigabytes would take far too long.
void fill_tiled(ggml_tensor* t, uint64_t seed) {
  const int64_t cols = t->ne[0];
  const int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
  const int64_t block = std::min<int64_t>(rows, std::max<int64_t>(1, (1 << 18) / cols));
  const auto values = synthetic_f32(static_cast<size_t>(cols * block), seed, 0.05f);
  const auto chunk = quantize(t->type, values.data(), cols, block);
  std::vector<uint8_t> all(ggml_nbytes(t));
  for (size_t at = 0; at < all.size(); at += chunk.size())
    std::memcpy(all.data() + at, chunk.data(), std::min(chunk.size(), all.size() - at));
  set_tensor(t, all.data());
}

void set_random(ggml_tensor* t, uint64_t seed) {
  const auto v = synthetic_f32(static_cast<size_t>(ggml_nelements(t)), seed);
  set_tensor(t, v.data());
}

// Runs `once` for opt.seconds (after one warm-up call) and returns calls per second.
double calls_per_second(const Options& opt, const std::function<void()>& once) {
  once();
  const double start = now_seconds();
  double n = 0, elapsed = 0;
  do {
    throw_if_cancelled();
    once();
    n += 1;
    elapsed = now_seconds() - start;
  } while (elapsed < opt.seconds);
  return n / elapsed;
}

// Each sample covers the time since the one before, so this is started before
// the first timing.
FreqSampler& clock_sampler() {
  static FreqSampler clock;
  return clock;
}

// Effective clock since the previous row, so that slowdown under load shows.
void stamp_clock(Json& row) {
  const double mhz = clock_sampler().sample_mhz();
  if (mhz > 0) row.set("effective_mhz", mhz);
}

void add_row(const Options& opt, Json& rows, const std::string& test, const std::string& unit, int threads,
             uint64_t bytes, const std::string& backend, const std::function<double()>& sample) {
  Json row = measure("tensor", test, unit, threads, bytes, backend, opt.repeat, sample);
  stamp_clock(row);
  rows.push(row);
}

// A timing row in milliseconds per call, with the median and 95th percentile of
// the individual calls beside the usual median of the samples.
Json latency_row(const Options& opt, const std::string& test, int threads, uint64_t bytes, const std::string& backend,
                 const std::function<void()>& once) {
  std::vector<double> calls;
  once();  // warm up outside the record
  Json row = measure("tensor", test, "ms", threads, bytes, backend, opt.repeat, [&] {
    const double start = now_seconds();
    double n = 0, last = start;
    do {
      throw_if_cancelled();
      once();
      const double now = now_seconds();
      calls.push_back((now - last) * 1000);
      last = now;
      n += 1;
    } while (last - start < opt.seconds);
    return (last - start) * 1000 / n;
  });
  std::sort(calls.begin(), calls.end());
  auto at = [&](double q) { return calls[static_cast<size_t>(q * static_cast<double>(calls.size() - 1) + 0.5)]; };
  stamp_clock(row);
  row.set("p50", at(0.50)).set("p95", at(0.95)).set("calls", static_cast<uint64_t>(calls.size()));
  return row;
}

// Dense matrix product. Returns the best single-vector GB/s seen.
double dense(const Options& opt, Json& rows, Cpu& cpu, const std::string& format, bool repacked, double size,
             int batch) {
  const ggml_backend_buffer_type_t buft = repacked ? cpu.repack_type() : nullptr;
  if (repacked && !buft) return 0;
  constexpr int64_t cols = 4096;
  const double row_bytes = static_cast<double>(ggml_row_size(parse_type(format), cols));
  const int64_t nrows = std::max<int64_t>(32, static_cast<int64_t>(size / row_bytes) / 32 * 32);
  Store w(1, buft), in(1);
  ggml_tensor* wt = w.add(parse_type(format), cols, nrows);
  ggml_tensor* xt = in.add(GGML_TYPE_F32, cols, batch);
  w.allocate();
  in.allocate();
  if (repacked && !repack_ready(wt)) return 0;
  fill_tiled(wt, 21);
  set_random(xt, 22);
  Graph g;
  ggml_tensor* y = ggml_mul_mat(g.ctx(), wt, xt);
  g.output(y);
  const std::string label = format + (repacked ? "_repacked" : "");
  const double bytes = static_cast<double>(ggml_nbytes(wt));
  const bool single = batch == 1;
  add_row(opt, rows, "matmul_b" + std::to_string(batch), single ? "GB/s of weights" : "GMAC/s", cpu.threads(),
          ggml_nbytes(wt), label, [&] {
            const double rate = calls_per_second(opt, [&] { g.run(cpu); });
            return single ? rate * bytes / 1e9 : rate * static_cast<double>(cols * nrows * batch) / 1e9;
          });
  return single ? rows.items().back().get("median").number() : 0;
}

// One mixture-of-experts layer at the workload's size, several distinct copies
// visited in turn so that weights come from RAM, as they would in a real model.
void moe_layer(const Options& opt, Json& rows, Cpu& cpu, const Workload& w, double budget, bool repacked) {
  const ggml_backend_buffer_type_t buft = repacked ? cpu.repack_type() : nullptr;
  if (repacked && !buft) return;
  const ggml_type type = parse_type(w.expert_format);
  const int64_t hidden = static_cast<int64_t>(w.hidden), inter = static_cast<int64_t>(w.expert_intermediate);
  const int k = static_cast<int>(w.active_experts);
  // As llama.cpp does: a width Q4_K cannot hold gets a 32-value block format.
  const ggml_type down_type = inter % ggml_blck_size(type) == 0 ? type : GGML_TYPE_Q4_0;
  const std::string label =
      w.expert_format + (down_type == type ? "" : "+" + type_label(down_type)) + (repacked ? "_repacked" : "");
  const double row_up = static_cast<double>(ggml_row_size(type, hidden));
  const double per_expert = row_up * static_cast<double>(inter) * (w.gated_mlp ? 2 : 1) +
                            static_cast<double>(ggml_row_size(down_type, inter)) * static_cast<double>(hidden);
  // Fewer experts only when memory is too small for a full layer (quick tests).
  int64_t experts = static_cast<int64_t>(w.experts);
  experts = std::min(experts, std::max<int64_t>(2 * k, static_cast<int64_t>(budget / per_expert)));
  const int layers = static_cast<int>(std::clamp(budget / (per_expert * static_cast<double>(experts)), 1.0, 4.0));

  struct Layer {
    std::unique_ptr<Store> store, experts;
    ggml_tensor *router, *gate, *up, *down;
  };
  std::vector<Layer> stack;
  uint64_t bytes = 0;
  for (int i = 0; i < layers; ++i) {
    throw_if_cancelled();
    Layer l{std::make_unique<Store>(1), std::make_unique<Store>(3, buft), nullptr, nullptr, nullptr, nullptr};
    l.router = l.store->add(GGML_TYPE_F32, hidden, experts);
    if (w.gated_mlp) l.gate = l.experts->add(type, hidden, inter, experts);
    l.up = l.experts->add(type, hidden, inter, experts);
    l.down = l.experts->add(down_type, inter, hidden, experts);
    l.store->allocate();
    l.experts->allocate();
    if (repacked && !(repack_ready(l.up) && repack_ready(l.down))) return;  // no faster layout for this format
    set_random(l.router, 31 + static_cast<uint64_t>(i));
    if (l.gate) fill_tiled(l.gate, 32);
    fill_tiled(l.up, 33);
    fill_tiled(l.down, 34);
    bytes += l.store->bytes() + l.experts->bytes();
    stack.push_back(std::move(l));
  }

  for (int batch : {1, 2, 4, 5, 8}) {
    constexpr int kInputs = 32;
    Store in(kInputs);
    std::vector<ggml_tensor*> x(kInputs);
    for (auto& t : x) t = in.add(GGML_TYPE_F32, hidden, batch);
    in.allocate();
    for (int i = 0; i < kInputs; ++i) set_random(x[static_cast<size_t>(i)], 100 + static_cast<uint64_t>(i));
    // One graph per (input, layer) pair, so that expert choices keep changing.
    std::vector<std::unique_ptr<Graph>> graphs;
    for (int i = 0; i < kInputs; ++i) {
      const Layer& l = stack[static_cast<size_t>(i % layers)];
      auto g = std::make_unique<Graph>();
      g->output(build_moe(g->ctx(), x[static_cast<size_t>(i)], l.router, l.gate, l.up, l.down, k,
                          GGML_UNARY_OP_SILU)
                    .out);
      graphs.push_back(std::move(g));
    }
    size_t next = 0;
    Json row = latency_row(opt, "moe_layer_b" + std::to_string(batch) + ":" + w.name, cpu.threads(), bytes, label,
                           [&] { graphs[next++ % graphs.size()]->run(cpu); });
    row.set("experts_in_test", experts).set("layers_in_memory", layers);
    rows.push(row);
  }
}

// Operations outside the expert layers, at Qwen-like shapes from the workload.
void other_operations(const Options& opt, Json& rows, Cpu& cpu, const Workload& w, double budget) {
  const int64_t hidden = static_cast<int64_t>(w.hidden);
  {
    const ggml_type type = parse_type(w.other_format);
    const double row = static_cast<double>(ggml_row_size(type, hidden));
    int64_t vocab = static_cast<int64_t>(std::min(w.vocab, budget / row));
    vocab = vocab / 32 * 32;
    Store weights(1);
    ggml_tensor* wt = weights.add(type, hidden, vocab);
    weights.allocate();
    fill_tiled(wt, 41);
    Store in(1);
    ggml_tensor* xt = in.add(GGML_TYPE_F32, hidden, 1);
    in.allocate();
    set_random(xt, 42);
    Graph g;
    g.output(ggml_mul_mat(g.ctx(), wt, xt));
    rows.push(latency_row(opt, "output_projection:" + w.name, cpu.threads(), ggml_nbytes(wt), w.other_format,
                          [&] { g.run(cpu); }));
  }
  if (w.linear_layers > 0) {
    // Delta-rule state of one layer: read it, then write the updated copy.
    const int64_t kd = static_cast<int64_t>(w.linear_key_dim);
    const int64_t vd = static_cast<int64_t>(w.linear_value_heads * w.linear_value_dim);
    const int64_t layers = static_cast<int64_t>(w.linear_layers);
    Store state(static_cast<size_t>(layers) + 2);
    std::vector<ggml_tensor*> s(static_cast<size_t>(layers));
    for (auto& t : s) t = state.add(GGML_TYPE_F32, kd, vd);
    ggml_tensor* key = state.add(GGML_TYPE_F32, kd);
    ggml_tensor* value = state.add(GGML_TYPE_F32, 1, vd);
    state.allocate();
    for (auto* t : s) set_random(t, 51);
    set_random(key, 52);
    set_random(value, 53);
    std::vector<std::unique_ptr<Graph>> graphs;
    for (auto* t : s) {
      auto g = std::make_unique<Graph>();
      ggml_context* c = g->ctx();
      ggml_tensor* decayed = ggml_scale(c, t, 0.97f);
      ggml_tensor* read = ggml_mul_mat(c, decayed, key);
      ggml_tensor* delta = ggml_scale(c, ggml_sub(c, value, ggml_reshape_2d(c, read, 1, vd)), 0.1f);
      ggml_tensor* outer = ggml_mul_mat(c, ggml_reshape_2d(c, key, 1, kd), delta);
      g->output(ggml_add(c, decayed, outer));
      graphs.push_back(std::move(g));
    }
    size_t next = 0;
    rows.push(latency_row(opt, "recurrent_state_update:" + w.name, cpu.threads(), ggml_nbytes(s[0]), "f32",
                          [&] { graphs[next++ % graphs.size()]->run(cpu); }));
  }
  {
    // Attention of one full layer over a 2048-token window, F16 keys and values.
    const int64_t hd = static_cast<int64_t>(w.global_head_dim), groups = static_cast<int64_t>(w.global_kv_heads);
    const int64_t queries = static_cast<int64_t>(w.heads) / std::max<int64_t>(1, groups), window = 2048;
    Store kv(2);
    ggml_tensor* kt = kv.add(GGML_TYPE_F16, hd, window * groups);
    ggml_tensor* vt = kv.add(GGML_TYPE_F16, window, hd * groups);
    kv.allocate();
    fill_tiled(kt, 61);
    fill_tiled(vt, 62);
    Store in(1);
    ggml_tensor* q = in.add(GGML_TYPE_F32, hd, queries * groups);
    in.allocate();
    set_random(q, 63);
    Graph g(512);
    ggml_context* c = g.ctx();
    for (int64_t i = 0; i < groups; ++i) {
      ggml_tensor* k_i = ggml_view_2d(c, kt, hd, window, kt->nb[1], static_cast<size_t>(i * window) * kt->nb[1]);
      ggml_tensor* v_i = ggml_view_2d(c, vt, window, hd, vt->nb[1], static_cast<size_t>(i * hd) * vt->nb[1]);
      ggml_tensor* q_i = ggml_view_2d(c, q, hd, queries, q->nb[1], static_cast<size_t>(i * queries) * q->nb[1]);
      ggml_tensor* p = ggml_soft_max(c, ggml_scale(c, ggml_mul_mat(c, k_i, q_i), 1.0f / std::sqrt(static_cast<float>(hd))));
      g.output(ggml_mul_mat(c, v_i, p));
    }
    rows.push(latency_row(opt, "attention_2048:" + w.name, cpu.threads(), ggml_nbytes(kt) + ggml_nbytes(vt), "f16",
                          [&] { g.run(cpu); }));
  }
}

}  // namespace

void bench_tensor(const Options& opt, Json& rows) {
  const std::vector<Workload> workloads = load_workloads(opt);
  clock_sampler();
  const std::vector<int> threads = thread_list(opt);
  // Weights held at once: --memory-mb, else 4 GiB or a third of free memory.
  double budget = static_cast<double>(opt.memory_mb) * 1048576.0;
  if (budget <= 0) {
    const double free_bytes = static_cast<double>(available_ram_bytes());
    budget = free_bytes > 0 ? std::min(4294967296.0, free_bytes / 3) : 1073741824.0;
  }
  // Matrix size in bytes. Four times the largest cache seen on these CPUs (the
  // 128 MB of the i5-8259U), so that weights really come from RAM.
  const double matrix = std::min(536870912.0, budget / 4);

  // Which thread count and which 4-bit layout stream weights fastest.
  double best = 0;
  int best_threads = threads.front();
  for (int t : threads) {
    progress("tensor: Q4_K matrix-vector, " + std::to_string(t) + " threads");
    Cpu cpu(t);
    const double rate = std::max(dense(opt, rows, cpu, "q4_k", false, matrix, 1),
                                 dense(opt, rows, cpu, "q4_k", true, matrix, 1));
    if (rate > best) {
      best = rate;
      best_threads = t;
    }
  }

  Cpu cpu(best_threads);
  progress("tensor: batch of 8 and other number formats, " + std::to_string(best_threads) + " threads");
  dense(opt, rows, cpu, "q4_k", false, matrix, 8);
  dense(opt, rows, cpu, "q4_k", true, matrix, 8);
  for (const char* format : {"q4_0", "mxfp4", "q8_0", "f16", "f32"}) {
    for (int batch : {1, 8}) dense(opt, rows, cpu, format, false, matrix, batch);
    if (std::string(format) == "q4_0")
      for (int batch : {1, 8}) dense(opt, rows, cpu, format, true, matrix, batch);
  }

  for (const Workload& w : workloads) {
    progress("tensor: expert layer and other operations for " + w.name);
    for (bool repacked : {false, true}) moe_layer(opt, rows, cpu, w, budget / 2, repacked);
    other_operations(opt, rows, cpu, w, budget / 2);
  }
}

}  // namespace ate
