// ate-attn: long-context attention for one or a few new tokens, ggml's operation against
// ATE's kernel, on random data with gpt-oss-20b's shapes. No model is loaded.
//
//   ate-attn            check the results, then time both at 256 and 4352 rows
//   ate-attn --check    check the results only
//
// Every timed run starts after reading a large buffer, so keys and values come
// from memory as they do between a real model's weight reads.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/cpu/attn_decode.hpp"
#include "backends/cpu/ggml_cpu.hpp"

namespace {

using ate::AttnDecode;

struct Shape {
  int dim = 64, n_head = 64, n_head_kv = 8, layers = 12;
  int64_t n_kv = 4352;
  int64_t masked_tail = 100;  // unused rows at the end, as llama.cpp pads the cache
  int n_tokens = 1;          // new tokens attended at once, each seeing one row more than the last
  bool sinks = true;
  float q_gain = 1.0f;       // above 1 makes attention sharply peaked
  int holes = 0;             // 1: unused rows scattered, as a wrapped sliding window leaves them; 2: finite penalties
};

struct Data {
  Shape s;
  std::vector<float> q, sinks;            // q: [n_tokens][n_head][dim]
  std::vector<uint16_t> k, v, mask;  // k, v: [layer][n_kv][n_head_kv][dim]; mask: [n_tokens][n_kv]
  size_t layer_elems() const { return static_cast<size_t>(s.n_kv) * s.n_head_kv * s.dim; }
  float scale() const { return 1.0f / std::sqrt(static_cast<float>(s.dim)); }
};

Data make_data(const Shape & s, unsigned seed) {
  Data d;
  d.s = s;
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  auto f16 = [&](float x) { return static_cast<uint16_t>(ggml_fp32_to_fp16(x)); };
  d.q.resize(static_cast<size_t>(s.n_head) * s.dim * s.n_tokens);
  for (auto & x : d.q) x = normal(rng) * s.q_gain;
  d.sinks.resize(s.n_head);
  for (auto & x : d.sinks) x = normal(rng) * s.q_gain;
  const size_t n = d.layer_elems() * s.layers;
  // A pool of random values, reused: drawing 100 million normals is too slow.
  std::vector<uint16_t> pool(1 << 20);
  for (auto & x : pool) x = f16(normal(rng));
  d.k.resize(n);
  d.v.resize(n);
  for (size_t i = 0; i < n; i += 64) {
    const size_t len = std::min<size_t>(64, n - i);
    std::memcpy(&d.k[i], &pool[rng() % (pool.size() - 64)], len * 2);
    std::memcpy(&d.v[i], &pool[rng() % (pool.size() - 64)], len * 2);
  }
  d.mask.assign(s.n_kv, f16(0.0f));
  for (int64_t i = std::max<int64_t>(0, s.n_kv - s.masked_tail); i < s.n_kv; ++i) {
    d.mask[i] = f16(-std::numeric_limits<float>::infinity());
  }
  for (int64_t i = 0; i < s.n_kv; ++i) {
    if (s.holes == 1 && (i < s.n_kv / 3 || i % 5 == 0 || (i > 200 && i < 400))) d.mask[i] = f16(-std::numeric_limits<float>::infinity());
    if (s.holes == 2 && i % 3 == 0) d.mask[i] = f16(-2.5f);
  }
  // one mask per token: earlier tokens must not see the rows of later ones
  const std::vector<uint16_t> one = d.mask;
  d.mask.clear();
  for (int t = 0; t < s.n_tokens; ++t) {
    std::vector<uint16_t> m = one;
    const int64_t used = s.n_kv - s.masked_tail;
    for (int64_t i = std::max<int64_t>(0, used - (s.n_tokens - 1 - t)); i < s.n_kv; ++i) {
      m[i] = f16(-std::numeric_limits<float>::infinity());
    }
    d.mask.insert(d.mask.end(), m.begin(), m.end());
  }
  return d;
}

struct Inputs {
  ate::Store store{64};
  ggml_tensor * q, * sinks, * mask;
  std::vector<ggml_tensor *> k, v;
  explicit Inputs(const Data & d) {
    const Shape & s = d.s;
    q = store.add(GGML_TYPE_F32, s.dim, s.n_head, s.n_tokens);
    sinks = store.add(GGML_TYPE_F32, s.n_head);
    mask = store.add(GGML_TYPE_F16, s.n_kv, s.n_tokens);
    for (int l = 0; l < s.layers; ++l) {
      k.push_back(store.add(GGML_TYPE_F16, static_cast<int64_t>(s.dim) * s.n_head_kv, s.n_kv));
      v.push_back(store.add(GGML_TYPE_F16, static_cast<int64_t>(s.dim) * s.n_head_kv, s.n_kv));
    }
    store.allocate();
    ate::set_tensor(q, d.q.data());
    ate::set_tensor(sinks, d.sinks.data());
    ate::set_tensor(mask, d.mask.data());
    for (int l = 0; l < s.layers; ++l) {
      ate::set_tensor(k[l], d.k.data() + d.layer_elems() * l);
      ate::set_tensor(v[l], d.v.data() + d.layer_elems() * l);
    }
  }
};

// The graph llama.cpp builds for one new token.
ggml_tensor * upstream_layer(ggml_context * c, const Data & d, Inputs & in, int l) {
  const Shape & s = d.s;
  auto kv_view = [&](ggml_tensor * t) {
    ggml_tensor * x = ggml_view_3d(c, t, s.dim, s.n_head_kv, s.n_kv, ggml_row_size(t->type, s.dim),
                                   ggml_row_size(t->type, static_cast<int64_t>(s.dim) * s.n_head_kv), 0);
    return ggml_permute(c, x, 0, 2, 1, 3);
  };
  ggml_tensor * q = ggml_permute(c, ggml_view_3d(c, in.q, s.dim, s.n_head, s.n_tokens, in.q->nb[1], in.q->nb[2], 0), 0, 2, 1, 3);
  ggml_tensor * out = ggml_flash_attn_ext(c, q, kv_view(in.k[l]), kv_view(in.v[l]), in.mask, d.scale(), 0.0f, 0.0f);
  if (s.sinks) ggml_flash_attn_ext_set_sinks(out, in.sinks);
  ggml_prec_set_acc(out, GGML_PREC_F32);
  return out;
}

AttnDecode kernel_args(const Data & d, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
                       const ggml_tensor * mask, const ggml_tensor * sinks) {
  const Shape & s = d.s;
  AttnDecode a{};
  a.q = static_cast<const float *>(q->data);
  a.k = static_cast<const uint16_t *>(k->data);
  a.v = static_cast<const uint16_t *>(v->data);
  a.kv_row = static_cast<size_t>(s.dim) * s.n_head_kv;
  a.kv_head = s.dim;
  a.mask = static_cast<const uint16_t *>(mask->data);
  a.sinks = s.sinks ? static_cast<const float *>(sinks->data) : nullptr;
  a.dim = s.dim;
  a.n_head = s.n_head;
  a.n_head_kv = s.n_head_kv;
  a.n_kv = s.n_kv;
  a.scale = d.scale();
  a.n_tokens = s.n_tokens;
  return a;
}

// The same work as two custom operations on ggml's thread pool. The cache is cut
// into more parts than threads and each thread takes the next free one, so a
// slow thread does not hold up the rest.
constexpr int kPartsPerThread = 4;

struct Layer {
  const Data * data;
  std::atomic<int64_t> next{0};
  std::atomic<int> done{0};
  int read_ahead = 0;
  bool read_first = false;
};

// Several tokens: independent units that write their results directly.
void unit_op(ggml_tensor * dst, int, int nth, void * user) {
  Layer & layer = *static_cast<Layer *>(user);
  const AttnDecode a = kernel_args(*layer.data, dst->src[0], dst->src[1], dst->src[2], dst->src[3], dst->src[4]);
  const int units = ate::attn_decode_units(a);
  for (int64_t u; (u = layer.next.fetch_add(1, std::memory_order_relaxed)) < units;) {
    ate::attn_decode_unit(a, static_cast<int>(u), static_cast<float *>(dst->data));
  }
  if (layer.done.fetch_add(1) + 1 == nth) {  // last thread out: ready for the next run
    layer.next = 0;
    layer.done = 0;
  }
}

void chunk_op(ggml_tensor * dst, int, int, void * user) {
  Layer & layer = *static_cast<Layer *>(user);
  const Data & d = *layer.data;
  AttnDecode a = kernel_args(d, dst->src[0], dst->src[1], dst->src[2], dst->src[3], dst->src[4]);
  a.read_ahead = layer.read_ahead;
  a.read_first = layer.read_first;
  const int64_t parts = dst->ne[1];
  const int64_t len = (a.n_kv + parts - 1) / parts;
  for (int64_t p; (p = layer.next.fetch_add(1, std::memory_order_relaxed)) < parts;) {
    float * out = reinterpret_cast<float *>(static_cast<char *>(dst->data) + p * dst->nb[1]);
    ate::attn_decode_chunk(a, std::min(p * len, a.n_kv), std::min((p + 1) * len, a.n_kv), out);
  }
}

void combine_op(ggml_tensor * dst, int ith, int, void * user) {
  if (ith != 0) return;
  Layer & layer = *static_cast<Layer *>(user);
  layer.next.store(0, std::memory_order_relaxed);  // ready for the next run
  const Data & d = *layer.data;
  AttnDecode a{};
  a.dim = d.s.dim;
  a.n_head = d.s.n_head;
  a.sinks = d.s.sinks ? static_cast<const float *>(dst->src[1]->data) : nullptr;
  const ggml_tensor * parts = dst->src[0];
  std::vector<const float *> p;
  for (int64_t i = 0; i < parts->ne[1]; ++i) {
    p.push_back(reinterpret_cast<const float *>(static_cast<const char *>(parts->data) + i * parts->nb[1]));
  }
  ate::attn_decode_combine(a, p.data(), static_cast<int>(p.size()), static_cast<float *>(dst->data));
}

ggml_tensor * ate_layer(ggml_context * c, Layer & state, Inputs & in, int l, int threads,
                        int parts_per_thread = kPartsPerThread) {
  const Shape & s = state.data->s;
  AttnDecode sizes{};
  sizes.dim = s.dim;
  sizes.n_head = s.n_head;
  ggml_tensor * args[5] = {in.q, in.k[l], in.v[l], in.mask, in.sinks};
  if (s.n_tokens > 1) {
    return ggml_custom_4d(c, GGML_TYPE_F32, s.dim, s.n_head, s.n_tokens, 1, args, 5, unit_op, threads, &state);
  }
  ggml_tensor * parts = ggml_custom_4d(c, GGML_TYPE_F32, static_cast<int64_t>(ate::attn_decode_partial_size(sizes)),
                                       static_cast<int64_t>(threads) * parts_per_thread, 1, 1, args, 5, chunk_op,
                                       threads, &state);
  ggml_tensor * args2[2] = {parts, in.sinks};
  return ggml_custom_4d(c, GGML_TYPE_F32, s.dim, s.n_head, 1, 1, args2, 2, combine_op, 1, &state);
}

// Plain double-precision attention, written for clarity.
std::vector<double> reference(const Data & d, int l) {
  const Shape & s = d.s;
  const int group = s.n_head / s.n_head_kv;
  const uint16_t * k = d.k.data() + d.layer_elems() * l;
  const uint16_t * v = d.v.data() + d.layer_elems() * l;
  std::vector<double> out(static_cast<size_t>(s.n_head) * s.dim * s.n_tokens), score(s.n_kv);
  for (int t = 0; t < s.n_tokens; ++t)
  for (int h = 0; h < s.n_head; ++h) {
    const size_t head = static_cast<size_t>(h / group) * s.dim;
    double top = s.sinks ? d.sinks[h] : -std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < s.n_kv; ++i) {
      double x = 0.0;
      const uint16_t * row = k + i * s.n_head_kv * s.dim + head;
      for (int c = 0; c < s.dim; ++c) x += static_cast<double>(d.q[(static_cast<size_t>(t) * s.n_head + h) * s.dim + c]) * ggml_fp16_to_fp32(row[c]);
      score[i] = x * d.scale() + ggml_fp16_to_fp32(d.mask[t * s.n_kv + i]);
      top = std::max(top, score[i]);
    }
    double sum = s.sinks ? std::exp(d.sinks[h] - top) : 0.0;
    double * o = &out[(static_cast<size_t>(t) * s.n_head + h) * s.dim];
    for (int64_t i = 0; i < s.n_kv; ++i) {
      const double w = std::exp(score[i] - top);
      if (w == 0.0) continue;
      sum += w;
      const uint16_t * row = v + i * s.n_head_kv * s.dim + head;
      for (int c = 0; c < s.dim; ++c) o[c] += w * ggml_fp16_to_fp32(row[c]);
    }
    if (sum != 0.0) {
      for (int c = 0; c < s.dim; ++c) o[c] /= sum;
    }
  }
  return out;
}

double max_error(const std::vector<float> & got, const std::vector<double> & want) {
  double worst = 0.0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double e = std::abs(got[i] - want[i]);
    if (!(e <= worst)) worst = e;  // a NaN is kept
  }
  return worst;
}

// Returns false if ATE's result is further from the reference than allowed.
bool check() {
  bool ok = true;
  struct Case {
    Shape s;
    int threads;
  };
  std::vector<Case> cases;
  for (const int64_t n_kv : {1, 7, 63, 64, 65, 300, 511, 512, 4352}) {
    for (const int threads : {1, 4, 8}) {
      Shape s;
      s.n_kv = n_kv;
      s.layers = 1;
      s.masked_tail = n_kv > 100 ? 100 : 0;
      cases.push_back({s, threads});
    }
  }
  Shape other;  // a different head grouping, no sinks, mostly masked like a sliding window
  other.layers = 1, other.n_head = 32, other.n_head_kv = 2, other.n_kv = 640, other.masked_tail = 500, other.sinks = false;
  cases.push_back({other, 4});
  Shape empty;  // every row masked: only the sinks remain
  empty.layers = 1, empty.n_kv = 128, empty.masked_tail = 128;
  cases.push_back({empty, 4});

  // other head sizes and groupings, sharp attention, and irregular masks
  struct Heads { int dim, n_head, n_head_kv; };
  for (const Heads h : {Heads{32, 32, 8}, Heads{64, 32, 8}, Heads{96, 24, 4}, Heads{128, 16, 8}, Heads{64, 64, 4},
                        Heads{128, 32, 2}, Heads{64, 40, 4}, Heads{64, 2, 1}, Heads{64, 64, 8},
                        Heads{160, 8, 2}, Heads{256, 8, 1}, Heads{256, 16, 2}, Heads{512, 8, 2}, Heads{512, 16, 2}}) {
    for (const int64_t n_kv : {9, 777, 1500}) {
      for (const float gain : {1.0f, 8.0f}) {
        for (const int holes : {0, 1, 2}) {
          Shape s;
          s.dim = h.dim, s.n_head = h.n_head, s.n_head_kv = h.n_head_kv;
          s.layers = 1, s.n_kv = n_kv, s.q_gain = gain, s.holes = holes;
          s.masked_tail = n_kv > 100 ? 100 : 0;
          cases.push_back({s, n_kv == 777 ? 8 : 3});
        }
      }
    }
  }

  // several tokens at once
  for (const Heads h : {Heads{64, 64, 8}, Heads{32, 32, 8}, Heads{128, 16, 8}, Heads{64, 40, 4}, Heads{96, 24, 4},
                        Heads{256, 8, 2}, Heads{512, 16, 2}}) {
    for (const int n_tokens : {2, 3, 4, 5, 8, 13, 32}) {
      for (const int64_t n_kv : {40, 700}) {
        for (const int holes : {0, 1}) {
          Shape s;
          s.dim = h.dim, s.n_head = h.n_head, s.n_head_kv = h.n_head_kv;
          s.layers = 1, s.n_kv = n_kv, s.n_tokens = n_tokens, s.holes = holes, s.q_gain = holes ? 8.0f : 1.0f;
          s.masked_tail = n_kv > 100 ? 100 : 0;
          cases.push_back({s, n_tokens % 2 ? 3 : 8});
        }
      }
    }
  }

  double worst_up = 0.0, worst_ate = 0.0;
  for (const Case & c : cases) {
    Data d = make_data(c.s, 7);
    Inputs in(d);
    ate::Cpu cpu(c.threads);
    ate::Graph g;
    ggml_tensor * up = upstream_layer(g.ctx(), d, in, 0);
    Layer state{&d};
    ggml_tensor * mine = ate_layer(g.ctx(), state, in, 0, c.threads);
    g.output(up);
    g.output(mine);
    g.run(cpu);
    g.run(cpu);  // a second run must give the same result
    const auto want = reference(d, 0);
    const double e_up = max_error(ate::get_f32(up), want), e_ate = max_error(ate::get_f32(mine), want);
    worst_up = std::max(worst_up, e_up);
    worst_ate = std::max(worst_ate, e_ate);
    // Sharp attention magnifies ordinary rounding, so allow as much there as ggml itself shows.
    if (!(e_ate <= std::max(1e-5, 3.0 * e_up))) {  // 1e-5: twice ggml's own worst case
      ok = false;
      std::printf("FAIL rows %lld dim %d heads %d/%d gain %g holes %d threads %d: error %.3g (ggml %.3g)\n",
                  static_cast<long long>(c.s.n_kv), c.s.dim, c.s.n_head, c.s.n_head_kv, c.s.q_gain, c.s.holes,
                  c.threads, e_ate, e_up);
    }
  }
  std::printf("check: %zu cases, largest error against double precision: ggml %.2g, ATE %.2g  %s\n", cases.size(),
              worst_up, worst_ate, ok ? "PASS" : "FAIL");
  return ok;
}

double median_ms(ate::Cpu & cpu, ate::Graph & g, const std::vector<uint64_t> & flush, int runs) {
  static volatile uint64_t sink;
  std::vector<double> t;
  for (int i = -1; i < runs; ++i) {  // the first run is a warm-up
    uint64_t sum = 0;
    for (size_t j = 0; j < flush.size(); j += 8) sum += flush[j];
    sink = sum;
    (void)sink;
    const auto a = std::chrono::steady_clock::now();
    g.run(cpu);
    const auto b = std::chrono::steady_clock::now();
    if (i >= 0) t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

void bench() {
  const std::vector<uint64_t> flush((384u << 20) / 8, 1);
  std::printf("\n12 full-context layers (median of 9 runs, milliseconds)\n");
  std::printf("threads  tokens  rows   ggml ms   ATE ms   faster by\n");
  for (const int threads : {4, 8}) {
    for (const int n_tokens : {1, 2, 4, 8, 16, 32}) {
      for (const int64_t n_kv : {256, 4352}) {
        Shape s;
        s.n_kv = n_kv;
        s.n_tokens = n_tokens;
        s.masked_tail = 100;
        Data d = make_data(s, 11);
        Inputs in(d);
        ate::Cpu cpu(threads);
        ate::Graph a(1024), b(1024);
        for (int l = 0; l < s.layers; ++l) a.output(upstream_layer(a.ctx(), d, in, l));
        std::vector<std::unique_ptr<Layer>> state;
        for (int l = 0; l < s.layers; ++l) {
          state.push_back(std::make_unique<Layer>());
          state.back()->data = &d;
          b.output(ate_layer(b.ctx(), *state.back(), in, l, threads));
        }
        const double up = median_ms(cpu, a, flush, 9), mine = median_ms(cpu, b, flush, 9);
        std::printf("%7d  %6d  %4lld  %8.1f  %7.1f  %8.1fx\n", threads, n_tokens, static_cast<long long>(n_kv), up, mine,
                    up / mine);
        std::fflush(stdout);
      }
    }
  }
}

// One new token with the head shapes of particular models: is the kernel faster than ggml for them too?
void shapes() {
  const std::vector<uint64_t> flush((384u << 20) / 8, 1);
  struct Model {
    const char * name;
    int dim, n_head, n_head_kv;
  };
  const Model models[] = {{"gpt-oss 20b", 64, 64, 8},       {"gemma4 e2b, windowed", 256, 8, 1},
                          {"gemma4 e4b, windowed", 256, 8, 2}, {"gemma4 e4b, full", 512, 8, 2},
                          {"gemma4 26b, windowed", 256, 16, 8}, {"gemma4 26b, full", 512, 16, 2}};
  std::printf("\nONE NEW TOKEN, 4 layers (middle of 9 runs, ms)\n\n");
  std::printf("  shape                  head size  heads/shared  threads  rows   ggml ms   ATE ms   faster by\n");
  for (const Model & m : models) {
    for (const int threads : {4, 8}) {
      for (const int64_t n_kv : {1024, 4096}) {
        Shape s;
        s.dim = m.dim, s.n_head = m.n_head, s.n_head_kv = m.n_head_kv, s.layers = 4, s.n_kv = n_kv, s.masked_tail = 100;
        Data d = make_data(s, 11);
        Inputs in(d);
        ate::Cpu cpu(threads);
        ate::Graph a(1024), b(1024);
        for (int l = 0; l < s.layers; ++l) a.output(upstream_layer(a.ctx(), d, in, l));
        std::vector<std::unique_ptr<Layer>> state;
        for (int l = 0; l < s.layers; ++l) {
          state.push_back(std::make_unique<Layer>());
          state.back()->data = &d;
          b.output(ate_layer(b.ctx(), *state.back(), in, l, threads));
        }
        const double up = median_ms(cpu, a, flush, 9), mine = median_ms(cpu, b, flush, 9);
        std::printf("  %-22s %9d  %9d/%-2d  %7d  %4lld  %8.1f  %7.1f  %8.2fx\n", m.name, m.dim, m.n_head, m.n_head_kv,
                    threads, static_cast<long long>(n_kv), up, mine, up / mine);
        std::fflush(stdout);
      }
    }
  }
}

// Reads the keys and values and does nothing else with them: the time memory alone would take.
struct Reader {
  const Data * data;
};

void read_op(ggml_tensor * dst, int ith, int nth, void * user) {
  const Data & d = *static_cast<Reader *>(user)->data;
  float total = 0.0f;
  for (const std::vector<uint16_t> * t : {&d.k, &d.v}) {
    const size_t lines = t->size() / 32, from = lines * ith / nth, to = lines * (ith + 1) / nth;
    for (size_t i = from; i < to; ++i) total += static_cast<float>((*t)[i * 32]);  // one value of each cache line
  }
  static_cast<float *>(dst->data)[ith] = total;
}

// Why the look-back step is slow: the same step as in the model (one new token, 12 layers that see the
// whole chat), timed as it is and with the keys and values asked for earlier.
bool lookback() {
  struct Variant {
    const char * name;
    int read_ahead;
    bool read_first;
    int parts_per_thread;
  };
  const Variant variants[] = {{"as it is now", 0, false, 4},          {"ask 4 rows ahead", 4, false, 4},
                              {"ask 8 rows ahead", 8, false, 4},      {"ask 16 rows ahead", 16, false, 4},
                              {"ask for the whole part first", 0, true, 4}, {"smaller parts", 0, false, 16},
                              {"smaller parts, asked first", 0, true, 16}};
  const std::vector<uint64_t> flush((384u << 20) / 8, 1);
  Shape s;
  Data d = make_data(s, 11);
  Inputs in(d);
  bool same = true;
  std::printf("\nLOOKING BACK OVER THE CHAT: one new word, %d layers, %lld rows, 8 threads (middle of 15 runs, ms)\n\n",
              s.layers, static_cast<long long>(s.n_kv));
  std::printf("  way of reading                  turn 1   turn 2\n");
  std::vector<std::vector<float>> first_out;
  double ms[2][sizeof(variants) / sizeof(variants[0])] = {};
  for (int turn = 0; turn < 2; ++turn) {
    int i = 0;
    for (const Variant & v : variants) {
      ate::Cpu cpu(8);
      ate::Graph g(1024);
      std::vector<std::unique_ptr<Layer>> state;
      std::vector<ggml_tensor *> out;
      for (int l = 0; l < s.layers; ++l) {
        state.push_back(std::make_unique<Layer>());
        state.back()->data = &d;
        state.back()->read_ahead = v.read_ahead;
        state.back()->read_first = v.read_first;
        out.push_back(ate_layer(g.ctx(), *state.back(), in, l, 8, v.parts_per_thread));
        g.output(out.back());
      }
      ms[turn][i++] = median_ms(cpu, g, flush, 15);
      for (int l = 0; l < s.layers; ++l) {
        const std::vector<float> got = ate::get_f32(out[l]);
        if (static_cast<int>(first_out.size()) <= l) first_out.push_back(got);
        for (size_t j = 0; j < got.size(); ++j) same &= std::fabs(got[j] - first_out[l][j]) < 1e-4f;
      }
    }
  }
  for (size_t i = 0; i < sizeof(variants) / sizeof(variants[0]); ++i) {
    std::printf("  %-30s %7.2f  %7.2f\n", variants[i].name, ms[0][i], ms[1][i]);
  }
  {
    ate::Cpu cpu(8);
    ate::Graph g(1024);
    Reader reader{&d};
    ggml_tensor * args[1] = {in.q};
    g.output(ggml_custom_4d(g.ctx(), GGML_TYPE_F32, 8, 1, 1, 1, args, 1, read_op, 8, &reader));
    std::printf("  %-30s %7.2f   (%.0f MB)\n", "only reading them, no math", median_ms(cpu, g, flush, 15),
                (d.k.size() + d.v.size()) * 2 / 1e6);
  }
  std::printf("\n  same results every way: %s\n", same ? "yes" : "NO <-- do not trust");
  return same;
}

}  // namespace

int main(int argc, char ** argv) {
  if (!ate::attn_decode_supported(64, 64, 8)) {
    std::printf("this build or CPU has no AVX2 kernel; nothing to do\n");
    return 2;
  }
  const bool ok = check();
  if (argc > 1 && std::string(argv[1]) == "--check") return ok ? 0 : 1;
  if (!ok) return 1;
  if (argc > 1 && std::string(argv[1]) == "--lookback") return lookback() ? 0 : 1;
  if (argc > 1 && std::string(argv[1]) == "--shapes") return shapes(), 0;
  bench();
  return 0;
}
