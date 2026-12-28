// ATE_ATTN_BITS against llama.cpp itself: a BF16 weight table named like an attention table, times F32
// vectors, once through ATE's 8-bit / 4-bit copy and once as llama.cpp computes it when the same
// weights are stored as Q8_0 / Q4_0. Shapes are gpt-oss's. The two must give the same numbers.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ate_hooks.h"
#include "ggml-cpu.h"
#include "ggml.h"

// y = w x, computed by ggml on the CPU
static std::vector<float> run(ggml_type type, const std::vector<float> & w, const std::vector<float> & x,
                              int64_t n_col, int64_t n_row, int64_t n_vec, int threads) {
    ggml_context * ctx = ggml_init({ (size_t) 512 * 1024 * 1024, nullptr, false });
    ggml_tensor * a = ggml_new_tensor_2d(ctx, type, n_col, n_row);
    ggml_set_name(a, "blk.0.attn_q.weight");
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_col, n_vec);
    ggml_quantize_chunk(type, w.data(), a->data, 0, n_row, n_col, nullptr);
    memcpy(b->data, x.data(), x.size() * sizeof(float));
    ggml_tensor * y = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    if (ggml_graph_compute_with_ctx(ctx, graph, threads) != GGML_STATUS_SUCCESS) exit(1);
    std::vector<float> out((float *) y->data, (float *) y->data + n_row * n_vec);
    ggml_free(ctx);
    return out;
}

int main() {
    ggml_cpu_init();
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 0.05f);
    int failed = 0;
    const int64_t shapes[3][2] = { {2880, 4096}, {2880, 512}, {4096, 2880} };  // q, k and v, output
    for (const auto & shape : shapes) {
        const int64_t n_col = shape[0], n_row = shape[1];
        std::vector<float> w(n_col * n_row);
        for (float & v : w) v = normal(rng);
        // as stored in the model: rounded to BF16
        std::vector<ggml_bf16_t> half(w.size());
        ggml_fp32_to_bf16_row(w.data(), half.data(), w.size());
        ggml_bf16_to_fp32_row(half.data(), w.data(), w.size());
        for (int64_t n_vec : {1, 5, 64}) {
            std::vector<float> x(n_col * n_vec);
            for (float & v : x) v = 20 * normal(rng);
            ggml_ate_set_attn_bits(0);
            const std::vector<float> full = run(GGML_TYPE_BF16, w, x, n_col, n_row, n_vec, 4);
            float scale = 0;
            for (float v : full) scale = std::max(scale, std::fabs(v));
            for (int bits : {8, 4}) {
                const ggml_type type = bits == 8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
                const std::vector<float> reference = run(type, w, x, n_col, n_row, n_vec, 4);
                for (int threads : {1, 4, 8}) {
                    ggml_ate_set_attn_bits(bits);
                    const std::vector<float> mine = run(GGML_TYPE_BF16, w, x, n_col, n_row, n_vec, threads);
                    ggml_ate_set_attn_bits(0);
                    double gap = 0, lost = 0;
                    for (size_t i = 0; i < mine.size(); ++i) {
                        gap = std::max(gap, (double) std::fabs(mine[i] - reference[i]) / scale);
                        lost = std::max(lost, (double) std::fabs(mine[i] - full[i]) / scale);
                    }
                    // gap: to llama.cpp's own 8/4-bit result. lost: to the full 16-bit result, which must
                    // not be zero, or the copy was never used.
                    const bool ok = gap < 1e-4 && lost > 1e-4;
                    failed += !ok;
                    printf("%lld x %lld, %2lld vectors, %d-bit, %d threads: differs from llama.cpp by %.1e, "
                           "from full precision by %.1e: %s\n", (long long) n_col, (long long) n_row,
                           (long long) n_vec, bits, threads, gap, lost, ok ? "PASS" : "FAIL");
                }
            }
        }
    }
    printf("%s\n", failed ? "FAIL" : "PASS");
    return failed != 0;
}
