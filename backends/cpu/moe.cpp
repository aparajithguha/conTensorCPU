#include "backends/cpu/tensor.hpp"

namespace ate {

MoeGraph build_moe(ggml_context* c, ggml_tensor* x, ggml_tensor* router, ggml_tensor* gate, ggml_tensor* up,
                   ggml_tensor* down, int k, ggml_unary_op act) {
  ggml_tensor* probs = ggml_soft_max(c, ggml_mul_mat(c, router, x));  // [experts, tokens]
  ggml_tensor* ids = ggml_top_k(c, probs, k);                         // [k, tokens]
  ggml_tensor* weights = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, probs->ne[0], probs->ne[1]), ids);
  ggml_tensor* in = ggml_reshape_3d(c, x, x->ne[0], 1, x->ne[1]);
  ggml_tensor* h = ggml_mul_mat_id(c, up, in, ids);  // [inter, k, tokens]
  if (gate) h = ggml_mul(c, ggml_unary(c, ggml_mul_mat_id(c, gate, in, ids), act), h);
  else h = ggml_unary(c, h, act);
  ggml_tensor* y = ggml_mul(c, ggml_mul_mat_id(c, down, h, ids), weights);  // [hidden, k, tokens]
  ggml_tensor* sum = ggml_view_2d(c, y, y->ne[0], y->ne[2], y->nb[2], 0);
  for (int i = 1; i < k; ++i)
    sum = ggml_add(c, sum, ggml_view_2d(c, y, y->ne[0], y->ne[2], y->nb[2], static_cast<size_t>(i) * y->nb[1]));
  return {sum, ids};
}

}  // namespace ate
