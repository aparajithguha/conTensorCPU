// Runs a model for a few words, so that the engine says which of its speed-ups switched on.
#include <cstdio>
#include <vector>

#include "llama.h"

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_threads = cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    std::vector<llama_token> words(64);
    for (size_t i = 0; i < words.size(); ++i) words[i] = 1 + (llama_token) (i * 7 % 300);
    if (llama_decode(ctx, llama_batch_get_one(words.data(), (int) words.size()))) return 1;
    for (int i = 0; i < 3; ++i) {
        if (llama_decode(ctx, llama_batch_get_one(words.data() + i, 1))) return 1;
    }
    llama_synchronize(ctx);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
