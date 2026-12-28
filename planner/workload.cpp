#include "planner/workload.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "core/json.hpp"

namespace ate {

ParamCount count_params(const Workload& w) {
  const double matrices = w.gated_mlp ? 3 : 2;
  ParamCount p{};
  p.experts_all = w.layers() * w.experts * w.expert_params();
  p.experts_active = w.layers() * w.active_experts * w.expert_params();
  p.shared = w.layers() * matrices * w.hidden * w.shared_intermediate;
  p.router = w.layers() * w.hidden * w.experts;

  auto attention = [&](double head_dim, double kv_heads, bool shared_kv) {
    const double q = w.hidden * w.heads * head_dim, kv = w.hidden * kv_heads * head_dim;
    return q + kv * (shared_kv ? 1 : 2) + q;  // query, key/value, output projections
  };
  const double indexer = w.hidden * w.indexer_head_dim * (w.indexer_heads + w.indexer_kv_heads);
  p.attention = w.full_layers * (attention(w.global_head_dim, w.global_kv_heads, w.global_shared_kv) + indexer) +
                w.sliding_layers * attention(w.head_dim, w.kv_heads, w.shared_kv);

  // Gated delta-rule linear attention: query, key, value, gate and output projections.
  const double key = w.linear_key_heads * w.linear_key_dim, value = w.linear_value_heads * w.linear_value_dim;
  p.linear_attention = w.linear_layers * w.hidden * (2 * key + 3 * value);

  p.embedding = w.vocab * w.hidden;
  p.output = w.vocab * w.hidden;
  const double common = p.shared + p.router + p.attention + p.linear_attention;
  p.total = p.experts_all + common + p.embedding + (w.tied_output ? 0 : p.output);
  p.active = p.experts_active + common + p.output;
  return p;
}

// Rejects shapes the benchmarks cannot build, before anything is measured.
// ggml stops the whole program on a bad shape, so this must be done here.
static void check(const std::string& path, const Workload& w, const Json& j) {
  auto require = [&](bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(path + ": " + what);
  };
  for (const auto& [key, value] : j.members())
    if (value.type() == Json::Type::Number && key.rfind("published_", 0) != 0)
      require(value.number() == std::floor(value.number()) && value.number() <= 1e12, key + " must be a whole number");
  require(w.hidden >= 32 && w.hidden <= 65536 && std::fmod(w.hidden, 32) == 0, "hidden must be a multiple of 32");
  require(w.vocab >= 32 && w.vocab <= 1e7, "vocab must be from 32 to 10 million");
  require(w.layers() >= 1 && w.layers() <= 1000, "there must be from 1 to 1000 layers");
  require(w.experts >= 1 && w.experts <= 4096, "experts must be from 1 to 4096");
  require(w.active_experts >= 1 && w.active_experts <= w.experts, "active_experts must be from 1 to experts");
  require(w.expert_intermediate >= 32 && w.expert_intermediate <= 65536 && std::fmod(w.expert_intermediate, 32) == 0,
          "expert_intermediate must be a multiple of 32");
  require(w.max_context >= 1, "max_context must be positive");
  require(w.heads >= 1 && w.heads <= 1024, "heads must be from 1 to 1024");
  require(w.head_dim >= 1 && w.head_dim <= 4096 && w.global_head_dim >= 1 && w.global_head_dim <= 4096,
          "head_dim and global_head_dim must be from 1 to 4096");
  for (double kv : {w.kv_heads, w.global_kv_heads})
    require(kv >= 1 && kv <= w.heads && std::fmod(w.heads, kv) == 0, "kv heads must divide heads");
  if (w.linear_layers > 0)
    require(w.linear_key_heads >= 1 && w.linear_key_dim >= 1 && w.linear_value_heads >= 1 && w.linear_value_dim >= 1 &&
                w.linear_key_dim <= 4096 && w.linear_value_heads * w.linear_value_dim <= 65536,
            "linear layers need linear_key_heads, key_dim, value_heads and value_dim");
  for (const std::string& f : {w.expert_format, w.other_format})
    require(f == "q4_k" || f == "q4_0" || f == "q8_0" || f == "mxfp4" || f == "f16" || f == "f32",
            "unknown weight format '" + f + "'");
  require(w.published_total > 0 && w.published_active > 0, "published_total and published_active must be positive");
}

static Workload parse_workload(const std::string& path, const std::string& text) {
  Json j;
  try {
    j = Json::parse(text);
  } catch (const std::exception& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
  auto need = [&](const char* key, Json::Type type) -> const Json& {
    const Json& v = j.get(key);
    if (v.type() != type) throw std::runtime_error(path + ": missing or wrong type: " + key);
    return v;
  };
  auto num = [&](const char* key) {
    const double v = need(key, Json::Type::Number).number();
    if (!(v >= 0)) throw std::runtime_error(path + ": " + key + " must not be negative");
    return v;
  };
  auto text_of = [&](const char* key) { return need(key, Json::Type::String).str(); };
  auto flag = [&](const char* key) { return need(key, Json::Type::Bool).boolean(); };

  Workload w{};
  w.name = text_of("name");
  w.source = text_of("source");
  w.expert_format = text_of("expert_format");
  w.other_format = text_of("other_format");
#define ATE_NUM(field) w.field = num(#field)
  ATE_NUM(hidden); ATE_NUM(vocab); ATE_NUM(full_layers); ATE_NUM(sliding_layers); ATE_NUM(linear_layers);
  ATE_NUM(experts); ATE_NUM(active_experts); ATE_NUM(expert_intermediate); ATE_NUM(shared_intermediate);
  ATE_NUM(heads); ATE_NUM(kv_heads); ATE_NUM(head_dim); ATE_NUM(global_kv_heads); ATE_NUM(global_head_dim);
  ATE_NUM(sliding_window); ATE_NUM(attention_budget); ATE_NUM(max_context);
  ATE_NUM(indexer_heads); ATE_NUM(indexer_kv_heads); ATE_NUM(indexer_head_dim);
  ATE_NUM(linear_key_heads); ATE_NUM(linear_key_dim); ATE_NUM(linear_value_heads); ATE_NUM(linear_value_dim);
  ATE_NUM(ngram_reads_per_token); ATE_NUM(ngram_table_bytes); ATE_NUM(draft_layers);
  ATE_NUM(published_total); ATE_NUM(published_active); ATE_NUM(published_file_bytes);
#undef ATE_NUM
  w.tied_output = flag("tied_output");
  w.gated_mlp = flag("gated_mlp");
  w.shared_kv = flag("shared_kv");
  w.global_shared_kv = flag("global_shared_kv");
  check(path, w, j);
  return w;
}

std::vector<Workload> load_workloads(const Options& opt) {
  namespace fs = std::filesystem;
  fs::path dir = fs_path(opt.workloads.empty() ? "workloads" : opt.workloads);
  if (opt.workloads.empty() && !fs::is_directory(dir) && !opt.program_dir.empty())
    dir = fs_path(opt.program_dir) / "workloads";
  if (!fs::is_directory(dir)) throw UsageError("workload folder not found; pass --workloads FOLDER");
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(dir))
    if (e.path().extension() == ".json") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  std::vector<Workload> out;
  for (const auto& f : files) {
    std::ifstream in(f, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    const auto u8 = f.filename().u8string();
    out.push_back(parse_workload(std::string(u8.begin(), u8.end()), s.str()));
  }
  if (out.empty()) throw UsageError("no workload .json files found");
  return out;
}

}  // namespace ate
