// Attention for one or a few new tokens over a long KV cache, grouped by KV head.
//
// ggml's CPU decode path walks the whole cache once per query head, one row at a
// time. With grouped-query attention several query heads share the same keys and
// values, so this kernel takes eight query heads together and works on blocks of
// rows. Same math as the upstream operation; only the order of work differs.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ate {

struct AttnDecode {
  const float * q;         // [n_tokens][n_head][dim]
  const uint16_t * k;      // F16; row i of KV head h starts at k + i*kv_row + h*kv_head
  const uint16_t * v;      // F16; same strides
  size_t kv_row, kv_head;  // in elements
  const uint16_t * mask;   // F16, one value per token and row, added to the score; may be null
  const float * sinks;     // one per query head; may be null
  int dim;                 // key and value size per head, a multiple of 32
  int n_head, n_head_kv;   // n_head is a multiple of n_head_kv
  int64_t n_kv;
  float scale;
  size_t q_head = 0;       // floats between query heads; 0 means dim
  int n_tokens = 1;        // query tokens, each with its own mask
  size_t q_token = 0;      // floats between query tokens; 0 means n_head * q_head
  size_t mask_token = 0;   // mask elements between tokens; 0 means n_kv
  // Read-ahead, for timing experiments on the one-token path. Neither changes a result.
  int read_ahead = 0;       // ask for the keys and values this many rows before they are needed
  bool read_first = false;  // ask for all of a part's rows, in order, before the first head
};

// Floats in one partial result: per query head, max score, weight sum and the output sum.
inline size_t attn_decode_partial_size(const AttnDecode & a) { return static_cast<size_t>(a.n_head) * (2 + a.dim); }

// True when this build and CPU can run the kernel for these sizes.
bool attn_decode_supported(int dim, int n_head, int n_head_kv);

// One new token, split by rows: each thread takes a range, then the parts are merged.
// Attend over rows [begin, end). An empty range is allowed.
void attn_decode_chunk(const AttnDecode & a, int64_t begin, int64_t end, float * partial);

// Merge partial results (plus the sinks) into out, [n_head][dim].
void attn_decode_combine(const AttnDecode & a, const float * const * partials, int n_partials, float * out);

// Several new tokens, split by KV head and token group: each unit reads all rows and
// writes its own finished part of out, [n_tokens][n_head][dim], so nothing is merged.
constexpr int kAttnTokensPerUnit = 4;
inline int attn_decode_units(const AttnDecode & a) {
  return a.n_head_kv * ((a.n_tokens + kAttnTokensPerUnit - 1) / kAttnTokensPerUnit);
}
void attn_decode_unit(const AttnDecode & a, int unit, float * out);

}  // namespace ate
