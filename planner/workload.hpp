// Synthetic workload manifests: model shapes (never weights) and the sizes they imply.
#pragma once
#include <string>
#include <vector>

#include "core/util.hpp"

namespace ate {

struct Workload {
  std::string name, source, expert_format, other_format;
  double hidden, vocab, full_layers, sliding_layers, linear_layers;
  double experts, active_experts, expert_intermediate, shared_intermediate;
  double heads, kv_heads, head_dim, global_kv_heads, global_head_dim, sliding_window, attention_budget, max_context;
  double indexer_heads, indexer_kv_heads, indexer_head_dim;
  double linear_key_heads, linear_key_dim, linear_value_heads, linear_value_dim;
  double ngram_reads_per_token, ngram_table_bytes, draft_layers;
  double published_total, published_active, published_file_bytes;
  bool tied_output, gated_mlp, shared_kv, global_shared_kv;

  double layers() const { return full_layers + sliding_layers + linear_layers; }
  double expert_params() const { return (gated_mlp ? 3 : 2) * hidden * expert_intermediate; }  // one expert
};

// Parameters in the whole model and those touched for one token, by component.
struct ParamCount {
  double experts_all, experts_active, shared, router, attention, linear_attention, embedding, output;
  double total, active;
};

ParamCount count_params(const Workload& w);

// Every *.json in --workloads (default: ./workloads, then beside the program).
std::vector<Workload> load_workloads(const Options& opt);

}  // namespace ate
