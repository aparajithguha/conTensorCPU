// Is reading a prompt faster with the experts taking several words at once (ATE_MOE_BATCH), and does the
// model still say the same? Reads one long prompt with the switch off and on, twice each, in turn.
//
//   ate-moe-check model.gguf prompts.txt [prompt length in words]
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "llama.h"

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// the result goes to the window and into result-prompt.txt
static FILE * report = nullptr;
static void say(const char * format, ...) {
    va_list a;
    va_start(a, format);
    vprintf(format, a);
    va_end(a);
    if (report) {
        va_start(a, format);
        vfprintf(report, format, a);
        va_end(a);
        fflush(report);
    }
    fflush(stdout);
}

[[noreturn]] static void fail(const char * what) {
    say("FAILED: %s\n", what);
    exit(1);
}

int main(int argc, char ** argv) {
    if (argc < 3) fail("use: ate-moe-check model.gguf prompts.txt [prompt length in words]");
    const int want = argc > 3 ? atoi(argv[3]) : 2048;
    report = fopen("result-prompt.txt", "w");
    // as in the chat
    set_env("ATE_ATTN", "1");
    set_env("ATE_PACK", "1");
    set_env("ATE_SHORTCUT", "0");  // every word scored in full, so that only the experts differ
    set_env("ATE_MOE_BATCH", "0");

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) fail("the model did not load");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks;
    if (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) {  // tiny test model without a word list
        std::mt19937 rng(1);
        for (int i = 0; i < want; ++i) toks.push_back(rng() % n_vocab);
    } else {
        std::string text;
        FILE * pf = fopen(argv[2], "rb");
        if (!pf) fail("the prompts file is missing");
        for (int c; (c = fgetc(pf)) != EOF;) {
            if (c != '\r') text += (char) c;
        }
        fclose(pf);
        if (text.empty()) fail("the prompts file is empty");
        std::vector<llama_token> once(text.size() * 4 + 8);
        const int n = llama_tokenize(vocab, text.data(), (int) text.size(), once.data(), (int) once.size(), false, true);
        if (n <= 0) fail("the prompts could not be split into words");
        for (int i = 0; i < want; ++i) toks.push_back(once[i % n]);
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = want + 512;
    cp.n_batch = 512;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("no memory for the conversation");

    const int step = 16;  // scores are compared at every 16th word
    llama_batch batch = llama_batch_init(512, 0, 1);
    auto read = [&](std::vector<float> & scores) {
        llama_memory_clear(llama_get_memory(ctx), true);
        scores.clear();
        int64_t spent = 0;
        for (int i = 0; i < want; i += 512) {
            batch.n_tokens = std::min(512, want - i);
            for (int j = 0; j < batch.n_tokens; ++j) {
                batch.token[j] = toks[i + j];
                batch.pos[j] = i + j;
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j] = (i + j) % step == step - 1;
            }
            const int64_t start = llama_time_us();
            if (llama_decode(ctx, batch)) fail("reading the prompt failed");
            llama_synchronize(ctx);
            spent += llama_time_us() - start;
            for (int j = 0; j < batch.n_tokens; ++j) {
                if (!batch.logits[j]) continue;
                const float * l = llama_get_logits_ith(ctx, j);
                scores.insert(scores.end(), l, l + n_vocab);
            }
        }
        return want / (spent / 1e6);
    };

    std::vector<float> scores, reference;
    say("Reading a prompt of %d words. The first reading only warms up.\n", want);
    read(scores);
    double speed[2] = {0, 0}, worst = 0;
    long differ = 0, compared = 0;
    for (int turn = 1; turn <= 2; ++turn) {
        for (int on = 0; on < 2; ++on) {
            set_env("ATE_MOE_BATCH", on ? "1" : "0");
            const double s = read(scores);
            speed[on] += s / 2;
            say("  turn %d, %s: %.1f words a second\n", turn, on ? "several words at once" : "one word at a time   ", s);
            if (reference.empty()) {
                reference = scores;
                continue;
            }
            for (size_t p = 0; p + n_vocab <= scores.size(); p += n_vocab) {
                const float * a = &reference[p];
                const float * b = &scores[p];
                if (on) {
                    ++compared;
                    differ += std::max_element(a, a + n_vocab) - a != std::max_element(b, b + n_vocab) - b;
                    for (int v = 0; v < n_vocab; ++v) worst = std::max(worst, (double) std::fabs(a[v] - b[v]));
                }
            }
        }
    }
    say("\nPROMPT READING\n");
    say("  one word at a time (as now):   %.1f words a second\n", speed[0]);
    say("  several words at once:         %.1f words a second  (%.2f times)\n", speed[1], speed[1] / speed[0]);
    say("  same most likely next word:    %ld of %ld places checked\n", compared - differ, compared);
    say("  largest score difference:      %.5f\n", worst);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    if (report) fclose(report);
    return 0;
}
