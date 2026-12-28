// `ate validate`: every operator family, computed by ggml and by the independent
// reference in core/reference.cpp, compared against a fixed tolerance.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>

#include "backends/cpu/ggml_cpu.hpp"
#include "backends/cpu/tensor.hpp"
#include "core/reference.hpp"
#include "core/synthetic.hpp"
#include "planner/workload.hpp"

namespace ate {

namespace {

using ref::Vec;

// ||a - b|| / ||b||; infinity when sizes differ or a value is not finite.
double relative_error(const Vec& got, const Vec& want) {
  if (got.size() != want.size()) return INFINITY;
  double diff = 0, norm = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) return INFINITY;
    diff += std::pow(static_cast<double>(got[i]) - want[i], 2);
    norm += std::pow(static_cast<double>(want[i]), 2);
  }
  return norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

struct Report {
  Json& rows;
  void add(const std::string& test, const std::string& type, double error, double tolerance) {
    Json r = Json::object();
    r.set("section", "validate").set("test", test).set("backend", type).set("unit", "relative error");
    r.set("median", std::isfinite(error) ? error : 1e30).set("tolerance", tolerance);
    r.set("result", error <= tolerance ? "pass" : "FAIL");
    rows.push(r);
  }
};

Vec decode(ggml_type type, const std::vector<uint8_t>& bytes, size_t n) {
  switch (type) {
    case GGML_TYPE_F16: return ref::decode_f16(bytes.data(), n);
    case GGML_TYPE_Q8_0: return ref::decode_q8_0(bytes.data(), n);
    case GGML_TYPE_Q4_0: return ref::decode_q4_0(bytes.data(), n);
    case GGML_TYPE_Q4_K: return ref::decode_q4_k(bytes.data(), n);
    case GGML_TYPE_MXFP4: return ref::decode_mxfp4(bytes.data(), n);
    default: {
      Vec v(n);
      std::memcpy(v.data(), bytes.data(), n * sizeof(float));
      return v;
    }
  }
}

// ggml matrix product with weights in `type`; returns rows * n values.
Vec ggml_matmul(Cpu& cpu, ggml_type type, const std::vector<uint8_t>& weights, size_t rows, size_t cols,
                const Vec& x, size_t n, ggml_backend_buffer_type_t buft = nullptr) {
  Store w(1, buft), in(1);
  ggml_tensor* wt = w.add(type, static_cast<int64_t>(cols), static_cast<int64_t>(rows));
  ggml_tensor* xt = in.add(GGML_TYPE_F32, static_cast<int64_t>(cols), static_cast<int64_t>(n));
  w.allocate();
  in.allocate();
  set_tensor(wt, weights.data());
  set_tensor(xt, x.data());
  Graph g;
  ggml_tensor* y = ggml_mul_mat(g.ctx(), wt, xt);
  g.output(y);
  g.run(cpu);
  return get_f32(y);
}

bool repack_supported(Cpu& cpu, ggml_type type) {
  if (!cpu.repack_type()) return false;
  Store probe(1, cpu.repack_type());
  ggml_tensor* t = probe.add(type, 256, 32);
  probe.allocate();
  return repack_ready(t);
}

void quantization(Cpu& cpu, Report& report) {
  const std::pair<ggml_type, double> types[] = {
      {GGML_TYPE_F16, 5e-4}, {GGML_TYPE_Q8_0, 0.01}, {GGML_TYPE_Q4_0, 0.12}, {GGML_TYPE_Q4_K, 0.12},
      {GGML_TYPE_MXFP4, 0.2}};
  constexpr size_t cols = 1024, rows = 64;
  const Vec w = synthetic_f32(cols * rows, 101);
  const Vec x1 = synthetic_f32(cols, 102), x5 = synthetic_f32(cols * 5, 103);
  for (const auto& [type, loss] : types) {
    const std::string label = type_label(type);
    const auto bytes = quantize(type, w.data(), cols, rows);
    const Vec mine = decode(type, bytes, w.size());

    // Our decoder against ggml's own, then how much precision the format loses.
    Vec theirs(w.size());
    ggml_get_type_traits(type)->to_float(bytes.data(), theirs.data(), static_cast<int64_t>(theirs.size()));
    report.add("decode_matches_ggml", label, relative_error(mine, theirs), 1e-6);
    report.add("quantization_loss", label, relative_error(mine, w), loss);

    // ggml also quantizes the input for quantized weights, hence the looser bound.
    const double tol = ggml_is_quantized(type) ? 0.02 : 1e-3;
    report.add("matrix_vector", label,
               relative_error(ggml_matmul(cpu, type, bytes, rows, cols, x1, 1), ref::matmul(mine, rows, cols, x1, 1)), tol);
    report.add("matrix_matrix", label,
               relative_error(ggml_matmul(cpu, type, bytes, rows, cols, x5, 5), ref::matmul(mine, rows, cols, x5, 5)), tol);
    if ((type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_K) && repack_supported(cpu, type))
      report.add("matrix_vector_repacked", label,
                 relative_error(ggml_matmul(cpu, type, bytes, rows, cols, x1, 1, cpu.repack_type()),
                                ref::matmul(mine, rows, cols, x1, 1)),
                 tol);
  }
}

void boundaries(Cpu& cpu, Report& report) {
  // Sizes that do not divide evenly into vector registers or threads.
  double worst = 0;
  for (size_t cols : {size_t{1}, size_t{7}, size_t{33}, size_t{255}})
    for (size_t rows : {size_t{1}, size_t{3}, size_t{17}}) {
      const Vec w = synthetic_f32(cols * rows, cols * 31 + rows), x = synthetic_f32(cols, cols + rows);
      const auto bytes = quantize(GGML_TYPE_F32, w.data(), static_cast<int64_t>(cols), static_cast<int64_t>(rows));
      worst = std::max(worst, relative_error(ggml_matmul(cpu, GGML_TYPE_F32, bytes, rows, cols, x, 1),
                                             ref::matmul(w, rows, cols, x, 1)));
    }
  report.add("odd_sizes", "f32", worst, 1e-5);

  // Large sums: every weight and input the same, so the exact answer is known.
  constexpr size_t cols = 16384, rows = 16;
  for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
    for (float value : {1.0f, -1.0f}) {
      const Vec w(cols * rows, value), x(cols, 100.0f);
      const auto bytes = quantize(type, w.data(), cols, rows);
      const Vec want(rows, value * 100.0f * static_cast<float>(cols));
      report.add(value > 0 ? "large_sum_positive" : "large_sum_negative", type_label(type),
                 relative_error(ggml_matmul(cpu, type, bytes, rows, cols, x, 1), want), 0.01);
    }
    const Vec w = synthetic_f32(cols * rows, 9), zero(cols, 0.0f);
    report.add("zero_input", type_label(type),
               relative_error(ggml_matmul(cpu, type, quantize(type, w.data(), cols, rows), rows, cols, zero, 1),
                              Vec(rows, 0.0f)),
               1e-12);
  }

  // The same answer whatever the thread count.
  const Vec w = synthetic_f32(2048 * 256, 11), x = synthetic_f32(2048, 12);
  const auto bytes = quantize(GGML_TYPE_Q4_K, w.data(), 2048, 256);
  Cpu one(1);
  report.add("thread_independence", "q4_k",
             relative_error(ggml_matmul(cpu, GGML_TYPE_Q4_K, bytes, 256, 2048, x, 1),
                            ggml_matmul(one, GGML_TYPE_Q4_K, bytes, 256, 2048, x, 1)),
             1e-6);
}

void unary_and_norm(Cpu& cpu, Report& report) {
  constexpr size_t n = 1000;
  const Vec x = synthetic_f32(n, 201, 4.0f);
  Store in(1);
  ggml_tensor* xt = in.add(GGML_TYPE_F32, n);
  in.allocate();
  set_tensor(xt, x.data());
  Graph g;
  ggml_tensor* norm = ggml_rms_norm(g.ctx(), xt, 1e-6f);
  ggml_tensor* silu = ggml_silu(g.ctx(), xt);
  ggml_tensor* gelu = ggml_gelu(g.ctx(), xt);
  ggml_tensor* soft = ggml_soft_max(g.ctx(), xt);
  ggml_tensor* residual = ggml_add(g.ctx(), xt, norm);
  for (ggml_tensor* t : {norm, silu, gelu, soft, residual}) g.output(t);
  g.run(cpu);
  report.add("normalization_rms", "f32", relative_error(get_f32(norm), ref::rms_norm(x, 1e-6)), 1e-5);
  report.add("activation_silu", "f32", relative_error(get_f32(silu), ref::silu(x)), 1e-4);
  report.add("activation_gelu", "f32", relative_error(get_f32(gelu), ref::gelu(x)), 2e-3);
  report.add("softmax", "f32", relative_error(get_f32(soft), ref::softmax(x)), 1e-4);
  Vec sum = ref::rms_norm(x, 1e-6);
  for (size_t i = 0; i < n; ++i) sum[i] += x[i];
  report.add("residual_add", "f32", relative_error(get_f32(residual), sum), 1e-5);
}

void attention_and_position(Cpu& cpu, Report& report) {
  constexpr size_t positions = 24, dim = 64;
  const Vec q = synthetic_f32(positions * dim, 301), k = synthetic_f32(positions * dim, 302),
            v = synthetic_f32(positions * dim, 303);
  Store in(5);
  ggml_tensor* qt = in.add(GGML_TYPE_F32, dim, positions);
  ggml_tensor* kt = in.add(GGML_TYPE_F32, dim, positions);
  ggml_tensor* vt = in.add(GGML_TYPE_F32, dim, positions);
  ggml_tensor* pos = in.add(GGML_TYPE_I32, positions);
  ggml_tensor* mask = in.add(GGML_TYPE_F32, positions, positions);
  in.allocate();
  Vec future(positions * positions, 0.0f);  // hides keys that come after the query
  for (size_t query = 0; query < positions; ++query)
    for (size_t key = query + 1; key < positions; ++key) future[query * positions + key] = -INFINITY;
  set_tensor(mask, future.data());
  set_tensor(qt, q.data());
  set_tensor(kt, k.data());
  set_tensor(vt, v.data());
  std::vector<int32_t> p(positions);
  for (size_t i = 0; i < positions; ++i) p[i] = static_cast<int32_t>(i);
  set_tensor(pos, p.data());

  Graph g;
  ggml_context* c = g.ctx();
  ggml_tensor* scores = ggml_mul_mat(c, kt, qt);  // [keys, queries]
  scores = ggml_scale(c, scores, 1.0f / std::sqrt(static_cast<float>(dim)));
  scores = ggml_add(c, scores, mask);  // as llama.cpp masks
  ggml_tensor* weights = ggml_soft_max(c, scores);
  ggml_tensor* out = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, vt)), weights);  // [dim, queries]
  ggml_tensor* rot = ggml_rope_ext(c, ggml_reshape_3d(c, qt, dim, 1, positions), pos, nullptr, dim,
                                   GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
  g.output(out);
  g.output(rot);
  g.run(cpu);
  report.add("attention_causal", "f32", relative_error(get_f32(out), ref::causal_attention(q, k, v, positions, dim)), 1e-3);
  report.add("position_encoding", "f32", relative_error(get_f32(rot), ref::rope(q, positions, dim, 10000.0)), 1e-5);

  // Qwen rotates only a quarter of each head, pairing values half a section apart.
  constexpr size_t rotated = dim / 4;
  Graph partial;
  ggml_tensor* part =
      ggml_rope_ext(partial.ctx(), ggml_reshape_3d(partial.ctx(), qt, dim, 1, positions), pos, nullptr, rotated,
                    GGML_ROPE_TYPE_NEOX, 0, 1e7f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
  partial.output(part);
  partial.run(cpu);
  report.add("position_encoding_partial", "f32",
             relative_error(get_f32(part), ref::rope_partial(q, positions, dim, rotated, 1e7)), 1e-5);
}

// Sparse attention: pick positions with a small index, gather them, attend.
void indexed_attention(Cpu& cpu, Report& report) {
  constexpr int positions = 200, dim = 64, index_dim = 32, budget = 16;
  const Vec keys = synthetic_f32(positions * dim, 311), values = synthetic_f32(positions * dim, 312);
  const Vec index_keys = synthetic_f32(positions * index_dim, 313);
  const Vec q = synthetic_f32(dim, 314), index_q = synthetic_f32(index_dim, 315);
  Store in(5);
  ggml_tensor* kt = in.add(GGML_TYPE_F32, dim, positions);
  ggml_tensor* vt = in.add(GGML_TYPE_F32, dim, positions);
  ggml_tensor* ik = in.add(GGML_TYPE_F32, index_dim, positions);
  ggml_tensor* qt = in.add(GGML_TYPE_F32, dim);
  ggml_tensor* iq = in.add(GGML_TYPE_F32, index_dim);
  in.allocate();
  set_tensor(kt, keys.data());
  set_tensor(vt, values.data());
  set_tensor(ik, index_keys.data());
  set_tensor(qt, q.data());
  set_tensor(iq, index_q.data());

  Graph g;
  ggml_context* c = g.ctx();
  ggml_tensor* relevance = ggml_reshape_1d(c, ggml_mul_mat(c, ik, iq), positions);
  ggml_tensor* ids = ggml_top_k(c, relevance, budget);
  ggml_tensor* k_sel = ggml_get_rows(c, kt, ids);  // [dim, budget]
  ggml_tensor* v_sel = ggml_get_rows(c, vt, ids);
  ggml_tensor* p = ggml_soft_max(c, ggml_scale(c, ggml_reshape_1d(c, ggml_mul_mat(c, k_sel, qt), budget),
                                               1.0f / std::sqrt(static_cast<float>(dim))));
  ggml_tensor* out = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, v_sel)), p);
  g.output(ids);
  g.output(out);
  g.run(cpu);

  const auto want_ids = ref::top_k(ref::matmul(index_keys, positions, index_dim, index_q, 1), budget);
  const std::set<int> want(want_ids.begin(), want_ids.end());
  const auto got = get_i32(ids);
  int wrong = 0;
  for (int id : got) wrong += want.count(id) ? 0 : 1;
  report.add("attention_index_mismatches", "f32", wrong + std::abs(static_cast<int>(want.size() - got.size())), 0);
  report.add("attention_indexed", "f32",
             relative_error(get_f32(out),
                            ref::indexed_attention(q, keys, values, index_q, index_keys, positions, dim, index_dim, budget)),
             1e-4);
}

void expert_routing(Cpu& cpu, Report& report, ggml_type type) {
  const std::string label = type_label(type);
  // Router, top-k selection, per-expert matrices and weighted aggregation.
  constexpr int hidden = 256, inter = 256, experts = 32, k = 4, tokens = 3;
  const Vec router = synthetic_f32(hidden * experts, 401, 0.2f), x = synthetic_f32(hidden * tokens, 402);
  const Vec up = synthetic_f32(static_cast<size_t>(hidden) * inter * experts, 403);
  const Vec down = synthetic_f32(static_cast<size_t>(inter) * hidden * experts, 404);
  const auto up_q = quantize(type, up.data(), hidden, static_cast<int64_t>(inter) * experts);
  const auto down_q = quantize(type, down.data(), inter, static_cast<int64_t>(hidden) * experts);

  Store w(3), in(1);
  ggml_tensor* rt = w.add(GGML_TYPE_F32, hidden, experts);
  ggml_tensor* ut = w.add(type, hidden, inter, experts);
  ggml_tensor* dt = w.add(type, inter, hidden, experts);
  ggml_tensor* xt = in.add(GGML_TYPE_F32, hidden, tokens);
  w.allocate();
  in.allocate();
  set_tensor(rt, router.data());
  set_tensor(ut, up_q.data());
  set_tensor(dt, down_q.data());
  set_tensor(xt, x.data());

  Graph g;
  const MoeGraph moe = build_moe(g.ctx(), xt, rt, nullptr, ut, dt, k, GGML_UNARY_OP_SILU);
  g.output(moe.out);
  g.output(moe.ids);
  g.run(cpu);

  const Vec up_ref = decode(type, up_q, up.size());
  const Vec down_ref = decode(type, down_q, down.size());
  const Vec logits = ref::matmul(router, experts, hidden, x, tokens);
  const auto ids = get_i32(moe.ids);
  int wrong = 0;
  Vec want(static_cast<size_t>(hidden) * tokens, 0.0f);
  for (int t = 0; t < tokens; ++t) {
    const Vec probs = ref::softmax(Vec(logits.begin() + t * experts, logits.begin() + (t + 1) * experts));
    const auto chosen = ref::top_k(probs, k);
    const std::set<int> mine(chosen.begin(), chosen.end());
    for (int i = 0; i < k; ++i) wrong += mine.count(ids[static_cast<size_t>(t * k + i)]) ? 0 : 1;
    const Vec xv(x.begin() + t * hidden, x.begin() + (t + 1) * hidden);
    for (int e : chosen) {
      const auto block = static_cast<size_t>(hidden) * inter;
      const Vec u(up_ref.begin() + static_cast<long>(block * e), up_ref.begin() + static_cast<long>(block * (e + 1)));
      const Vec d(down_ref.begin() + static_cast<long>(block * e), down_ref.begin() + static_cast<long>(block * (e + 1)));
      const Vec y = ref::matmul(d, hidden, inter, ref::silu(ref::matmul(u, inter, hidden, xv, 1)), 1);
      for (int j = 0; j < hidden; ++j)
        want[static_cast<size_t>(t * hidden + j)] += probs[static_cast<size_t>(e)] * y[static_cast<size_t>(j)];
    }
  }
  report.add("expert_selection_mismatches", label, wrong, 0);
  report.add("expert_routing_aggregation", label, relative_error(get_f32(moe.out), want), 0.03);

  if (repack_supported(cpu, type)) {  // the faster 4-bit layout must give the same answer
    Store packed(2, cpu.repack_type());
    ggml_tensor* up2 = packed.add(type, hidden, inter, experts);
    ggml_tensor* down2 = packed.add(type, inter, hidden, experts);
    packed.allocate();
    set_tensor(up2, up_q.data());
    set_tensor(down2, down_q.data());
    Graph again;
    const MoeGraph fast = build_moe(again.ctx(), xt, rt, nullptr, up2, down2, k, GGML_UNARY_OP_SILU);
    again.output(fast.out);
    again.run(cpu);
    report.add("expert_routing_repacked", label, relative_error(get_f32(fast.out), want), 0.03);
  }
}

void lookup(Cpu& cpu, Report& report) {
  // Embedding lookup from a quantized table.
  constexpr int width = 256, vocab = 512, count = 5;
  const Vec table = synthetic_f32(width * vocab, 501);
  const auto table_q = quantize(GGML_TYPE_Q8_0, table.data(), width, vocab);
  Store tw(1), ti(1);
  ggml_tensor* tt = tw.add(GGML_TYPE_Q8_0, width, vocab);
  ggml_tensor* it = ti.add(GGML_TYPE_I32, count);
  tw.allocate();
  ti.allocate();
  set_tensor(tt, table_q.data());
  const std::vector<int32_t> rows = {0, 511, 7, 7, 300};
  set_tensor(it, rows.data());
  Graph lookup;
  ggml_tensor* got = ggml_get_rows(lookup.ctx(), tt, it);
  lookup.output(got);
  lookup.run(cpu);
  const Vec decoded = ref::decode_q8_0(table_q.data(), table.size());
  Vec expect;
  for (int32_t r : rows) expect.insert(expect.end(), decoded.begin() + r * width, decoded.begin() + (r + 1) * width);
  report.add("embedding_lookup", "q8_0", relative_error(get_f32(got), expect), 1e-6);
}

void recurrent_and_output(Cpu& cpu, Report& report) {
  // Gated delta-rule state update expressed with ggml operations.
  constexpr int kd = 64, vd = 64;
  const float gate = 0.97f, beta = 0.1f;
  const Vec s = synthetic_f32(kd * vd, 601), key = synthetic_f32(kd, 602, 0.2f), value = synthetic_f32(vd, 603);
  Store in(3);
  ggml_tensor* st = in.add(GGML_TYPE_F32, kd, vd);
  ggml_tensor* kt = in.add(GGML_TYPE_F32, kd);
  ggml_tensor* vt = in.add(GGML_TYPE_F32, 1, vd);
  in.allocate();
  set_tensor(st, s.data());
  set_tensor(kt, key.data());
  set_tensor(vt, value.data());
  Graph g;
  ggml_context* c = g.ctx();
  ggml_tensor* decayed = ggml_scale(c, st, gate);
  ggml_tensor* read = ggml_mul_mat(c, decayed, kt);  // [vd, 1]
  ggml_tensor* delta = ggml_scale(c, ggml_sub(c, vt, ggml_reshape_2d(c, read, 1, vd)), beta);  // [1, vd]
  ggml_tensor* outer = ggml_mul_mat(c, ggml_reshape_2d(c, kt, 1, kd), delta);  // [kd, vd]
  ggml_tensor* next = ggml_add(c, decayed, outer);
  g.output(next);
  g.run(cpu);
  report.add("recurrent_state_update", "f32", relative_error(get_f32(next), ref::delta_update(s, key, value, gate, beta)),
             1e-5);

  // Output projection: the most likely token must agree.
  constexpr size_t hidden = 512, vocab = 4096;
  const Vec w = synthetic_f32(hidden * vocab, 701), h = synthetic_f32(hidden, 702);
  const auto bytes = quantize(GGML_TYPE_Q8_0, w.data(), hidden, vocab);
  const Vec got = ggml_matmul(cpu, GGML_TYPE_Q8_0, bytes, vocab, hidden, h, 1);
  const Vec want = ref::matmul(ref::decode_q8_0(bytes.data(), w.size()), vocab, hidden, h, 1);
  report.add("output_projection", "q8_0", relative_error(got, want), 0.02);
  report.add("output_top_token_mismatch", "q8_0", ref::top_k(got, 1) == ref::top_k(want, 1) ? 0 : 1, 0);
}

}  // namespace

void validate(const Options& opt, Json& rows) {
  Report report{rows};
  const std::vector<int> list = thread_list(opt);
  Cpu cpu(*std::max_element(list.begin(), list.end()));

  // The generator must give the same bits on every machine.
  const Vec probe = synthetic_f32(4096, 1234);
  report.add("synthetic_data_identical_across_machines", "f32",
             fingerprint(probe.data(), probe.size() * sizeof(float)) == kSyntheticFingerprint ? 0 : 1, 0);

  progress("validate: quantization and matrix products");
  quantization(cpu, report);
  throw_if_cancelled();
  progress("validate: boundaries and accumulation");
  boundaries(cpu, report);
  throw_if_cancelled();
  progress("validate: normalization, activations, attention, positions");
  unary_and_norm(cpu, report);
  attention_and_position(cpu, report);
  indexed_attention(cpu, report);
  throw_if_cancelled();
  progress("validate: experts, lookup, recurrent state, output");
  expert_routing(cpu, report, GGML_TYPE_Q4_K);
  expert_routing(cpu, report, GGML_TYPE_MXFP4);
  lookup(cpu, report);
  recurrent_and_output(cpu, report);

  // Workload files must reproduce each model's published size.
  for (const Workload& w : load_workloads(opt)) {
    const ParamCount p = count_params(w);
    report.add("workload_total_size:" + w.name, "-", std::fabs(p.total - w.published_total) / w.published_total, 0.05);
    report.add("workload_active_size:" + w.name, "-", std::fabs(p.active - w.published_active) / w.published_active, 0.07);
  }
}

}  // namespace ate
