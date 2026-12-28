#include "planner/estimate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

#include "planner/workload.hpp"

namespace ate {

namespace {

constexpr double kOtherProgramsBytes = 4e9;  // assumed for the OS and other programs

struct Rates {
  double weight_gbps = 0;   // weights streamed and multiplied, single vector
  double gmacs = 0;         // multiply-accumulates per second when compute-bound
  double memory_gbps = 0;   // plain memory reads, for state and key/value traffic
  double sustained = 1;     // share of the peak rate kept under load
  double random_read_us = 0;  // fastest tested drive; 0 = not measured
  double ssd_mbps = 0;        // fastest sequential read; 0 = not measured
  double gpu_dispatch_us = 0;
  double total_ram = 0;
  double ram_headroom = 1;  // rated over configured memory speed
  std::string weight_source, gmac_source;
};

Json load(const std::string& path) {
  std::ifstream in(fs_path(path), std::ios::binary);
  if (!in) throw UsageError("cannot read " + path);
  std::ostringstream s;
  s << in.rdbuf();
  Json doc;
  try {
    doc = Json::parse(s.str());
  } catch (const std::exception& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
  if (doc.get("tool").str() != "ate") throw std::runtime_error(path + " is not an ate report");
  return doc;
}

double best_of(const Json& doc, const std::string& test, const std::string& unit, const std::string& backend = "") {
  double best = 0;
  for (const Json& r : doc.get("results").items())
    if (r.get("test").str() == test && r.get("unit").str() == unit &&
        r.get("backend").str().rfind(backend, 0) == 0)
      best = std::max(best, r.get("median").number());
  return best;
}

// Smallest positive value, for measures where less is better. 0 if none.
double least_of(const Json& doc, const std::string& test) {
  double best = 0;
  for (const Json& r : doc.get("results").items()) {
    const double v = r.get("median").number();
    if (r.get("test").str() == test && v > 0 && (best == 0 || v < best)) best = v;
  }
  return best;
}

// Mixing files from two machines gives a number that describes neither.
void check_tensor_report(const Json& profile, const Json& tensor, const std::string& path) {
  bool matrix = false, experts = false;
  for (const Json& r : tensor.get("results").items()) {
    const std::string& test = r.get("test").str();
    matrix |= test == "matmul_b1" && r.get("backend").str().rfind("q4_k", 0) == 0;
    experts |= test.rfind("moe_layer_b1:", 0) == 0;
  }
  if (!matrix || !experts) throw UsageError(path + " is not a finished 'benchmark tensor' report");
  const std::string a = profile.get("hardware").get("cpu").get("model").str();
  const std::string b = tensor.get("hardware").get("cpu").get("model").str();
  if (a.empty() || b.empty() || a != b)
    throw UsageError("--profile and --tensor must come from the same machine (processor '" + a + "' and '" + b + "')");
}

Rates rates_from(const Json& profile, const Json& tensor) {
  Rates r;
  r.total_ram = profile.get("hardware").get("memory").get("total_bytes").number();
  for (const Json& d : profile.get("hardware").get("memory").get("modules").items()) {
    const double rated = d.get("rated_mts").number(), now = d.get("configured_mts").number();
    if (now > 0 && rated > now && (r.ram_headroom == 1 || rated / now < r.ram_headroom)) r.ram_headroom = rated / now;
  }
  const double probe = best_of(profile, "q4_probe_from_ram", "GB/s of weights");
  r.memory_gbps = std::max({probe, best_of(profile, "read", "GB/s"), best_of(profile, "read_prefetch", "GB/s")});
  r.random_read_us = least_of(profile, "random_read_4k_p50_latency");
  r.ssd_mbps = best_of(profile, "sequential_read", "MB/s");
  r.gpu_dispatch_us = least_of(profile, "dispatch_and_wait");

  double first = 0, last = 0;
  for (const Json& row : profile.get("results").items())
    if (row.get("test").str() == "q4_probe_over_time") {
      if (first == 0) first = row.get("median").number();
      last = row.get("median").number();
    }
  if (first > 0) r.sustained = std::clamp(last / first, 0.05, 1.0);

  r.weight_gbps = best_of(tensor, "matmul_b1", "GB/s of weights", "q4_k");
  r.weight_source = "ggml Q4_K matrix-vector";
  if (r.weight_gbps <= 0) {
    r.weight_gbps = probe;
    r.weight_source = "4-bit probe from the profile (not ggml; run 'benchmark tensor' for a better figure)";
  }
  // A faster rate than RAM allows means the test matrix sat in a cache.
  if (r.weight_gbps > r.memory_gbps) {
    char note[160];
    std::snprintf(note, sizeof note, "memory read rate (ggml measured %.1f, faster than RAM, so from cache)",
                  r.weight_gbps);
    r.weight_source = note;
    r.weight_gbps = r.memory_gbps;
  }
  r.gmacs = best_of(tensor, "matmul_b8", "GMAC/s", "q4_k");
  r.gmac_source = "ggml Q4_K, batch of 8";
  if (r.gmacs <= 0) {
    r.gmacs = best_of(profile, "int8_dot_in_cache", "GMAC/s");
    r.gmac_source = "int8 dot in cache from the profile (optimistic)";
  }
  if (r.weight_gbps <= 0 || r.gmacs <= 0 || r.memory_gbps <= 0)
    throw std::runtime_error("the profile lacks memory and CPU results; run 'ate hardware profile' first");
  return r;
}

double format_bytes(const std::string& f) {  // bytes per weight
  if (f == "q4_k" || f == "q4_0") return 0.5625;
  if (f == "mxfp4") return 17.0 / 32;
  if (f == "q8_0") return 34.0 / 32;
  if (f == "f16") return 2;
  if (f == "f32") return 4;
  throw std::runtime_error("unknown weight format '" + f + "'");
}

struct Model {
  const Workload& w;
  ParamCount p;
  double expert_bpp, other_bpp;
  double file_scale = 1;  // published file size over the plain-format size

  explicit Model(const Workload& workload) : w(workload), p(count_params(workload)) {
    expert_bpp = format_bytes(w.expert_format);
    other_bpp = format_bytes(w.other_format);
    if (w.published_file_bytes > 0) {
      const double other_all = p.total - p.experts_all;
      file_scale = w.published_file_bytes / (p.experts_all * expert_bpp + other_all * other_bpp);
    }
  }
  double weight_bytes() const {
    return file_scale * (p.experts_all * expert_bpp + (p.total - p.experts_all) * other_bpp);
  }
};

struct Item {
  std::string name;
  double bytes = 0, macs = 0, ms = 0;
};

struct Pass {
  std::vector<Item> items;
  double ms = 0;
};

// Expected number of different experts used in one layer by n tokens.
double unique_experts(const Workload& w, double n) {
  return w.experts * (1 - std::pow(1 - w.active_experts / w.experts, n));
}

double state_bytes_per_layer(const Workload& w) {  // delta-rule state, FP32
  return w.linear_value_heads * w.linear_value_dim * w.linear_key_dim * 4;
}

// Bytes of keys and values that attention reads per layer group, for a
// conversation of `context` tokens. window 0 means the whole conversation.
double kv_bytes(double layers, double context, double window, double kv_heads, double head_dim, bool shared) {
  const double positions = window > 0 ? std::min(context, window) : context;
  return layers * positions * kv_heads * head_dim * (shared ? 1 : 2) * 2;  // F16
}

double indexer_bytes(const Workload& w, double layers, double context) {
  return layers * context * w.indexer_kv_heads * w.indexer_head_dim * 2;
}

// Memory the whole conversation cache occupies.
double cache_bytes(const Workload& w, double context) {
  return kv_bytes(w.full_layers, context, 0, w.global_kv_heads, w.global_head_dim, w.global_shared_kv) +
         kv_bytes(w.sliding_layers, context, w.sliding_window, w.kv_heads, w.head_dim, w.shared_kv) +
         indexer_bytes(w, w.full_layers, context);
}

// One forward pass over `tokens` new tokens. `calibration` is measured over
// modelled expert-layer time (0 = not measured, use the model alone).
Pass forward(const Model& m, const Rates& r, double tokens, double context, double calibration,
             double state_ms = 0) {
  const Workload& w = m.w;
  Pass pass;
  auto add = [&](const std::string& name, double bytes, double macs, double gbps) {
    Item it{name, bytes, macs, 0};
    it.ms = 1000 * std::max(bytes / (gbps * 1e9), macs / (r.gmacs * 1e9)) / r.sustained;
    pass.items.push_back(it);
  };
  const double L = w.layers();
  const double experts_bytes =
      L * unique_experts(w, tokens) * w.expert_params() * m.expert_bpp * m.file_scale;
  add("routed experts", experts_bytes, tokens * m.p.experts_active, r.weight_gbps);
  add("router", m.p.router * 4, tokens * m.p.router, r.weight_gbps);
  if (calibration > 0) {  // the measured layer includes the router
    const Item router = pass.items.back();
    pass.items.pop_back();
    Item& it = pass.items.back();
    it.name = "experts + router (measured)";
    it.bytes += router.bytes;
    it.macs += router.macs;
    it.ms = (it.ms + router.ms) * calibration;
  }
  const auto weights = [&](const std::string& name, double params) {
    if (params > 0) add(name, params * m.other_bpp * m.file_scale, tokens * params, r.weight_gbps);
  };
  weights("shared expert", m.p.shared);
  weights("attention projections", m.p.attention);
  weights("linear-attention projections", m.p.linear_attention);
  weights("output head", m.p.output);

  if (w.linear_layers > 0) {
    // Read and rewrite each layer's state once per pass.
    const double bytes = w.linear_layers * 2 * state_bytes_per_layer(w);
    add("recurrent state", bytes, tokens * bytes / 4, r.memory_gbps);
    // state_ms: measured time to update one layer for one token; tokens go one by one.
    const double measured = tokens * w.linear_layers * state_ms / r.sustained;
    if (measured > pass.items.back().ms) {
      pass.items.back().ms = measured;
      pass.items.back().name = "recurrent state (measured)";
    }
  }
  // Sparse attention reads at most its budget, but its index scans everything.
  const double full = kv_bytes(w.full_layers, context, w.attention_budget, w.global_kv_heads, w.global_head_dim,
                               w.global_shared_kv);
  const double slide = kv_bytes(w.sliding_layers, context, w.sliding_window, w.kv_heads, w.head_dim, w.shared_kv);
  const double positions_full = w.attention_budget > 0 ? std::min(context, w.attention_budget) : context;
  const double positions_slide = w.sliding_window > 0 ? std::min(context, w.sliding_window) : context;
  const double attention_macs = 2 * w.heads *
                                (w.full_layers * positions_full * w.global_head_dim +
                                 w.sliding_layers * positions_slide * w.head_dim);
  add("attention over context", full + slide + indexer_bytes(w, w.full_layers, context), tokens * attention_macs,
      r.memory_gbps);
  if (w.ngram_reads_per_token > 0) {
    Item it{"n-gram table lookups (SSD)", tokens * w.ngram_reads_per_token * 4096, 0, 0};
    it.ms = tokens * w.ngram_reads_per_token * r.random_read_us / 1000;
    pass.items.push_back(it);
  }
  for (const auto& it : pass.items) pass.ms += it.ms;
  return pass;
}

// The built-in drafter: full-attention expert layers plus the output head.
double draft_ms(const Model& m, const Rates& r, double context) {
  const Workload& w = m.w;
  const double experts = w.active_experts * w.expert_params();
  const double others = (m.p.shared + m.p.router) / w.layers() +
                        2 * w.hidden * (w.heads + w.global_kv_heads) * w.global_head_dim;
  const double bytes = m.file_scale * (w.draft_layers * (experts * m.expert_bpp + others * m.other_bpp) +
                                       m.p.output * m.other_bpp);
  const double macs = w.draft_layers * (experts + others) + m.p.output;
  const double history = kv_bytes(w.draft_layers, context, w.attention_budget, w.global_kv_heads, w.global_head_dim,
                                  w.global_shared_kv);
  return 1000 *
         (std::max(bytes / (r.weight_gbps * 1e9), macs / (r.gmacs * 1e9)) + history / (r.memory_gbps * 1e9)) /
         r.sustained;
}

// The quickest weight layout measured, as a runtime would choose. 0 if none.
double measured_moe(const Json& tensor, const std::string& name, int batch) {
  double best = 0;
  for (const Json& r : tensor.get("results").items())
    if (r.get("test").str() == "moe_layer_b" + std::to_string(batch) + ":" + name) {
      const double ms = r.get("median").number();
      if (ms > 0 && (best == 0 || ms < best)) best = ms;
    }
  return best;
}

// Measured layer time for a batch, interpolating between measured batch sizes.
// Returns 0 when the benchmark did not run at the model's full size.
double moe_at(const Json& tensor, const Workload& w, int batch) {
  for (const Json& row : tensor.get("results").items())
    if (row.get("test").str() == "moe_layer_b1:" + w.name && row.get("experts_in_test").number() < w.experts)
      return 0;
  int below = 0, above = 0;
  for (int b : {1, 2, 4, 5, 8}) {
    if (measured_moe(tensor, w.name, b) <= 0) continue;
    if (b <= batch) below = b;
    if (b >= batch && !above) above = b;
  }
  if (!below || !above) return 0;
  const double lo = measured_moe(tensor, w.name, below), hi = measured_moe(tensor, w.name, above);
  return below == above ? lo : lo + (hi - lo) * (batch - below) / (above - below);
}

// Measured time to update one layer's recurrent state, or 0 if not measured.
double state_update_ms(const Json& tensor, const Workload& w) {
  for (const Json& r : tensor.get("results").items())
    if (r.get("test").str() == "recurrent_state_update:" + w.name) return r.get("median").number();
  return 0;
}

// How the measured expert layer compares with the model's prediction for the
// same work (4-bit weights as benchmarked, no load slowdown). 0 = not measured.
double calibration(const Json& tensor, const Workload& w, Rates base, int tokens) {
  const double measured = moe_at(tensor, w, tokens);
  if (measured <= 0) return 0;
  Model plain(w);
  plain.file_scale = 1;
  base.sustained = 1;
  const Pass pass = forward(plain, base, tokens, 0, 0);
  return measured / ((pass.items[0].ms + pass.items[1].ms) / w.layers());
}

// Estimated tokens per second. draft = 0 is ordinary decoding; otherwise draft
// tokens are proposed, checked together, and accepted with probability p each.
// memory_speedup scales the memory rates; compute-bound work does not get faster.
double speed(const Model& m, const Rates& base, const Json& tensor, int context, int draft, double p,
             double memory_speedup = 1, bool fast_state = false) {
  const Workload& w = m.w;
  Rates r = base;
  r.weight_gbps *= memory_speedup;
  r.memory_gbps *= memory_speedup;
  auto pass = [&](int tokens) {
    return forward(m, r, tokens, context, calibration(tensor, w, base, tokens),
                   fast_state ? 0 : state_update_ms(tensor, w))
        .ms;
  };
  if (draft == 0) return 1000 / pass(1);
  double expected = 0, chance = 1;
  for (int i = 0; i <= draft; ++i, chance *= p) expected += chance;
  // Draft, verify draft + 1 at once, keep a copy of the state in case of undo.
  const double undo = 1000 * w.linear_layers * state_bytes_per_layer(w) * 2 / (r.memory_gbps * 1e9);
  return 1000 * expected / (draft * draft_ms(m, r, context) + undo + pass(draft + 1));
}

double best_drafted(const Model& m, const Rates& r, const Json& tensor, int context, double p, double speedup,
                    bool fast_state) {
  double best = speed(m, r, tensor, context, 0, p, speedup, fast_state);
  for (int k : {1, 2, 4}) best = std::max(best, speed(m, r, tensor, context, k, p, speedup, fast_state));
  return best;
}

std::string fmt(const char* f, ...) {
  char buf[256];
  va_list args;
  va_start(args, f);
  std::vsnprintf(buf, sizeof buf, f, args);
  va_end(args);
  return buf;
}

void row(Json& rows, const std::string& test, const std::string& model, const std::string& unit, double value) {
  Json r = Json::object();
  r.set("section", "estimate").set("test", test).set("backend", model).set("unit", unit).set("median", value);
  rows.push(r);
}

}  // namespace

std::string estimate(const Options& opt, Json& rows) {
  if (opt.profile.empty()) throw UsageError("estimate needs --profile FILE (a saved 'hardware profile')");
  const Json profile = load(opt.profile);
  if (profile.get("hardware").get("memory").get("total_bytes").number() <= 0)
    throw std::runtime_error(opt.profile + " is not a hardware profile");
  const Json tensor = opt.tensor.empty() ? Json::object() : load(opt.tensor);
  if (!opt.tensor.empty()) check_tensor_report(profile, tensor, opt.tensor);
  const Rates r = rates_from(profile, tensor);
  const std::vector<Workload> workloads = load_workloads(opt);

  std::string s = "ESTIMATES from measured hardware rates and model shapes. Not measured token speed.\n\n";
  s += fmt("weight streaming  %6.1f GB/s   %s\n", r.weight_gbps, r.weight_source.c_str());
  s += fmt("compute           %6.1f GMAC/s %s\n", r.gmacs, r.gmac_source.c_str());
  s += fmt("memory reads      %6.1f GB/s   profile\n", r.memory_gbps);
  s += fmt("kept under load   %6.1f %%      profile sustained test\n", 100 * r.sustained);
  s += fmt("context           %6d tokens  --context\n", opt.context);
  s += "Steps are added one after another (no overlap). Energy is not measured.\n";
  if (!opt.tensor.empty() && tensor.get("status").str() != "complete")
    s += "WARNING: the tensor benchmark did not finish; some figures use the model alone.\n";
  if (r.random_read_us <= 0)
    s += "WARNING: drive lookup delay was not measured; lookups are counted as free.\n";
  row(rows, "rate_weight_streaming", "-", "GB/s", r.weight_gbps);
  row(rows, "rate_compute", "-", "GMAC/s", r.gmacs);
  row(rows, "rate_sustained_share", "-", "ratio", r.sustained);

  for (const Workload& w : workloads) {
    throw_if_cancelled();
    const int context = static_cast<int>(std::min<double>(opt.context, w.max_context));
    const Model m(w);
    const double measured = moe_at(tensor, w, 1);
    const double ratio = calibration(tensor, w, r, 1);
    const Pass model = forward(m, r, 1, context, 0);
    const Pass best = forward(m, r, 1, context, ratio, state_update_ms(tensor, w));
    const double ram = m.weight_bytes() + cache_bytes(w, context) +
                       w.linear_layers * state_bytes_per_layer(w) * 2 + kOtherProgramsBytes;
    const bool fits = r.total_ram <= 0 || ram <= r.total_ram;

    s += fmt("\n== %s\n", w.name.c_str());
    if (context < opt.context)
      s += fmt("this model holds at most %d tokens; estimated at that length\n", context);
    s += fmt("parameters %.1f billion, %.2f billion used per token\n", m.p.total / 1e9, m.p.active / 1e9);
    s += fmt("weights %.1f GB (file size %.2f x plain format), conversation cache %.2f GB\n", m.weight_bytes() / 1e9,
             m.file_scale, cache_bytes(w, context) / 1e9);
    s += fmt("RAM needed about %.1f GB, counting %.0f GB for other programs: %s\n", ram / 1e9,
             kOtherProgramsBytes / 1e9, fits ? "fits" : "DOES NOT FIT");
    s += fmt("  %-30s %12s %10s %8s\n", "one token", "GB read", "G MACs", "ms");
    double bytes = 0, weight_bytes_read = 0;
    for (const Item& it : best.items) {
      s += fmt("  %-30s %12.3f %10.2f %8.2f\n", it.name.c_str(), it.bytes / 1e9, it.macs / 1e9, it.ms);
      row(rows, "ms_per_token:" + it.name, w.name, "ms", it.ms);
      bytes += it.bytes;
      if (it.name.rfind("recurrent state", 0) != 0 && it.name != "attention over context" &&
          it.name != "n-gram table lookups (SSD)")
        weight_bytes_read += it.bytes;
    }
    s += fmt("  %-30s %12.3f %10s %8.2f\n", "total", bytes / 1e9, "", best.ms);
    const double plain = 1000 / best.ms;
    row(rows, "tokens_per_second_plain", w.name, "tok/s (estimate)", plain);
    if (ratio > 0) {
      s += fmt("one expert layer: measured %.2f ms, model %.2f ms (ratio %.2f)\n", measured, measured / ratio, ratio);
      s += fmt("plain decoding: %.1f tok/s (model alone: %.1f)\n", plain, 1000 / model.ms);
      row(rows, "tokens_per_second_model_only", w.name, "tok/s (estimate)", 1000 / model.ms);
      row(rows, "expert_layer_measured_over_model", w.name, "ratio", ratio);
    } else {
      s += fmt("plain decoding: %.1f tok/s (expert layer not measured at full size)\n", plain);
    }
    if (!fits) {
      if (r.ssd_mbps > 0) {
        const double missing = std::min(1.0, (ram - r.total_ram) / m.weight_bytes());
        const double ssd_ms = 1000 * missing * weight_bytes_read / (r.ssd_mbps * 1e6);
        const double streamed = 1000 / (best.ms + ssd_ms);
        s += fmt("reading the %.0f%% that does not fit from the SSD: about %.1f tok/s\n", 100 * missing, streamed);
        row(rows, "tokens_per_second_streaming", w.name, "tok/s (estimate)", streamed);
      } else {
        s += "SSD read speed was not measured, so streaming is not estimated.\n";
      }
    }
    if (r.gpu_dispatch_us > 0)
      s += fmt("integrated GPU: not used (same RAM, no gain assumed); handing layers over would add %.1f ms\n",
               2 * w.layers() * r.gpu_dispatch_us / 1000);

    double best_draft = 0, needed_p = -1;
    int best_k = 0;
    if (w.draft_layers > 0) {
      s += "drafting with the built-in predictor; acceptance rates are HYPOTHETICAL:\n";
      s += fmt("  %-12s %8s %8s %8s\n", "acceptance", "draft 1", "draft 2", "draft 4");
      for (double p : {0.5, 0.6, 0.7, 0.8, 0.9}) {
        std::string line = fmt("  %3.0f%%        ", p * 100);
        for (int k : {1, 2, 4}) {
          const double value = speed(m, r, tensor, context, k, p);
          line += fmt(" %8.1f", value);
          row(rows, fmt("tokens_per_second_draft%d_accept%.0f", k, p * 100), w.name, "tok/s (estimate)", value);
          if (value > best_draft) {
            best_draft = value;
            best_k = k;
          }
          if (value >= opt.target && needed_p < 0) needed_p = p;
        }
        s += line + "\n";
      }
    }

    // What each available change would add.
    const bool drafts = w.draft_layers > 0;
    Model smaller(w);
    smaller.file_scale = 1;
    s += fmt("what would change it:%18s %8s %s\n", "", "plain", drafts ? "drafted 70%  drafted 90%" : "");
    auto lever = [&](const std::string& name, const std::string& id, const Model& model_used, double speedup,
                     bool fast_state = false) {
      const double plain_speed = speed(model_used, r, tensor, context, 0, 0, speedup, fast_state);
      std::string line = fmt("  %-36s %8.1f", name.c_str(), plain_speed);
      row(rows, "lever_plain:" + id, w.name, "tok/s (estimate)", plain_speed);
      if (drafts)
        for (double p : {0.7, 0.9}) {
          const double value = best_drafted(model_used, r, tensor, context, p, speedup, fast_state);
          line += fmt(" %11.1f", value);
          row(rows, fmt("lever_drafted%.0f:", p * 100) + id, w.name, "tok/s (estimate)", value);
        }
      s += line + "\n";
    };
    lever("as measured", "as_is", m, 1);
    if (r.ram_headroom > 1.01) lever("RAM at its rated speed", "rated_ram", m, r.ram_headroom);
    if (m.file_scale > 1.01) {
      lever("all-4-bit file (lower precision)", "small_file", smaller, 1);
      if (r.ram_headroom > 1.01) lever("both", "both", smaller, r.ram_headroom);
    }
    bool slow_state = false;
    for (const Item& it : best.items) slow_state |= it.name == "recurrent state (measured)";
    if (slow_state) {
      lever("state update at memory speed (to build)", "fast_state", m, 1, true);
      lever("everything above together", "all", smaller, std::max(1.0, r.ram_headroom), true);
    }

    if (!fits)
      s += "verdict: does not fit in this machine's RAM at this context length\n";
    else if (plain >= opt.target)
      s += fmt("verdict: reaches %.0f tok/s without drafting (estimate)\n", opt.target);
    else if (needed_p >= 0)
      s += fmt("verdict: %.0f tok/s needs drafting with acceptance of about %.0f%% or more (not yet tested)\n",
               opt.target, needed_p * 100);
    else if (w.draft_layers > 0)
      s += fmt("verdict: %.0f tok/s not reached; best estimate %.1f at draft length %d and 90%% acceptance\n",
               opt.target, best_draft, best_k);
    else
      s += fmt("verdict: %.1f tok/s plain; no built-in drafter in this model's config, %.0f tok/s not shown\n", plain,
               opt.target);
  }
  s += "\nLower-precision files may answer worse; that has not been tested here.";
  s += "\nNot modelled: tokenizer, sampling, graph building, vision parts, other programs running.\n";
  return s;
}

}  // namespace ate
