// Feeds fixed random tokens and saves the score vectors, for comparing two attention kernels: one token at a
// time, two conversations with a deleted tail, and several tokens per step as checking guesses does.
// Last, guessing ahead as llama-server does it: wrong guesses are removed again, and every accepted
// position must give the same scores as plain one-token decoding (checked here, within one run).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "llama.h"
int main(int argc, char ** argv) {
    const int threads = atoi(argv[3]);
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    // hybrid and recurrent models (Qwen3.5 / 3.6) cannot take a tail back, so those steps are left out
    const bool rewind = !llama_model_is_hybrid(model) && !llama_model_is_recurrent(model);
    FILE * out = fopen(argv[2], "wb");
    std::mt19937 rng(1);
    for (const int prompt : {20, 600, 4200}) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 8192; cp.n_batch = 512; cp.n_threads = threads; cp.n_threads_batch = threads;
        llama_context * ctx = llama_init_from_model(model, cp);
        std::vector<llama_token> toks(prompt);
        for (auto & t : toks) t = rng() % n_vocab;
        for (int i = 0; i < prompt; i += 512) {
            if (llama_decode(ctx, llama_batch_get_one(&toks[i], std::min(512, prompt - i)))) return 2;
        }
        for (int step = 0; step < 40; ++step) {
            llama_token t = rng() % n_vocab;
            if (llama_decode(ctx, llama_batch_get_one(&t, 1))) return 3;
            fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), n_vocab, out);
        }
        llama_free(ctx);
    }
    // two conversations in one context, then part of one deleted and continued
    for (const bool unified : {true, false}) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096; cp.n_batch = 512; cp.n_seq_max = 2; cp.kv_unified = unified;
        cp.n_threads = threads; cp.n_threads_batch = threads;
        llama_context * ctx = llama_init_from_model(model, cp);
        llama_batch b = llama_batch_init(512, 0, 1);
        int len[2] = {0, 0};
        auto feed = [&](int seq, int n) {  // n tokens in one batch; saves the last scores
            b.n_tokens = n;
            for (int i = 0; i < n; ++i) {
                b.token[i] = rng() % n_vocab; b.pos[i] = len[seq]++; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = i == n - 1;
            }
            if (llama_decode(ctx, b)) exit(4);
            fwrite(llama_get_logits_ith(ctx, n - 1), sizeof(float), n_vocab, out);
        };
        feed(0, 500); feed(1, 90);
        for (int i = 0; i < 20; ++i) feed(i % 2, 1);
        if (rewind) {
            llama_memory_seq_rm(llama_get_memory(ctx), 0, 200, -1);
            len[0] = 200;
        }
        for (int i = 0; i < 20; ++i) feed(i % 3 == 0 ? 1 : 0, 1);
        llama_batch_free(b);
        llama_free(ctx);
    }
    // several new tokens per step, as checking guesses does, with some guesses thrown away
    {
        auto cp = llama_context_default_params();
        cp.n_ctx = 8192; cp.n_batch = 512; cp.n_threads = threads; cp.n_threads_batch = threads;
        llama_context * ctx = llama_init_from_model(model, cp);
        llama_batch b = llama_batch_init(512, 0, 1);
        int len = 0;
        auto feed = [&](int n) {  // n tokens in one batch; saves every token's scores when n is small
            b.n_tokens = n;
            for (int i = 0; i < n; ++i) {
                b.token[i] = rng() % n_vocab; b.pos[i] = len++; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = n <= 32 || i == n - 1;
            }
            if (llama_decode(ctx, b)) exit(5);
            for (int i = n <= 32 ? 0 : n - 1; i < n; ++i) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, out);
        };
        for (int i = 0; i < 8; ++i) feed(512);
        const int sizes[] = {2, 3, 4, 5, 8, 16, 32, 1};
        for (int i = 0; i < 24; ++i) {
            const int n = sizes[i % 8];
            feed(n);
            if (rewind && i % 3 == 2) { llama_memory_seq_rm(llama_get_memory(ctx), 0, len - 1, -1); --len; }
        }
        llama_batch_free(b);
        llama_free(ctx);
    }
    // guess ahead, throw away what was wrong, and go far enough to reuse the sliding window's cells
    if (rewind) {
        const int prompt = 600, length = 1800;
        std::vector<llama_token> toks(length);
        for (auto & t : toks) t = rng() % n_vocab;
        auto cp = llama_context_default_params();
        cp.n_ctx = 8192; cp.n_batch = 512; cp.n_threads = threads; cp.n_threads_batch = threads;
        std::vector<std::vector<float>> plain(length);
        llama_context * ctx = llama_init_from_model(model, cp);
        if (llama_decode(ctx, llama_batch_get_one(toks.data(), 512))) return 6;
        if (llama_decode(ctx, llama_batch_get_one(&toks[512], prompt - 512))) return 6;
        for (int i = prompt; i < length; ++i) {
            if (llama_decode(ctx, llama_batch_get_one(&toks[i], 1))) return 6;
            const float * l = llama_get_logits_ith(ctx, -1);
            plain[i].assign(l, l + n_vocab);
        }
        llama_free(ctx);

        ctx = llama_init_from_model(model, cp);
        llama_batch b = llama_batch_init(512, 0, 1);
        if (llama_decode(ctx, llama_batch_get_one(toks.data(), 512))) return 7;
        if (llama_decode(ctx, llama_batch_get_one(&toks[512], prompt - 512))) return 7;
        float worst = 0.0f;
        int steps = 0, thrown = 0;
        for (int i = prompt; i < length; ++steps) {
            const int k = std::min<int>(rng() % 17, length - i - 1);  // guesses, as llama-server sends them
            const int right = rng() % (k + 1);                        // how many of them are correct
            b.n_tokens = 1 + k;
            for (int j = 0; j <= k; ++j) {
                b.token[j] = j <= right ? toks[i + j] : (toks[i + j] + 1) % n_vocab;
                b.pos[j] = i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1;
            }
            if (llama_decode(ctx, b)) return 7;
            for (int j = 0; j <= right; ++j) {
                const float * l = llama_get_logits_ith(ctx, j);
                for (int v = 0; v < n_vocab; ++v) worst = std::max(worst, std::fabs(l[v] - plain[i + j][v]));
            }
            if (right < k) {
                if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, i + right + 1, -1)) return 8;
                thrown += k - right;
            }
            i += 1 + right;
        }
        llama_batch_free(b);
        llama_free(ctx);
        printf("guessing: %d steps, %d wrong guesses removed, largest difference from plain decoding %.2g\n", steps, thrown, worst);
        if (!(worst < 0.02f)) return 9;
    }
    fclose(out);
    llama_model_free(model);
    return 0;
}
