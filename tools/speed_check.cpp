// How fast is one word with 4, 6, 7 or 8 threads, with and without read-ahead (ATE_AHEAD), and does the
// model still say the same? Reads a prompt once, then decodes the same words again and again, one at a
// time, under each setting. Settings take turns, so that a slow spell does not fall on one of them only.
//
//   ate-speed-check model.gguf prompts.txt [prompt length in words] [words timed per turn]
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "bf16_pack.hpp"  // ate::read_ahead
#include "ggml-cpu.h"
#include "llama.h"

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// the result goes to the window and into result-speed.txt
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

struct Setting {
    int threads, ahead;
    std::vector<double> ms;  // one entry per timed word, all turns
    double worst = 0;        // largest score difference to the same thread count without read-ahead
};

static double average(const std::vector<double> & v) {
    double sum = 0;
    for (double x : v) sum += x;
    return sum / v.size();
}

static double at(std::vector<double> v, double part) {
    std::sort(v.begin(), v.end());
    return v[(size_t) (part * (v.size() - 1))];
}

int main(int argc, char ** argv) {
    if (argc < 3) fail("use: ate-speed-check model.gguf prompts.txt [prompt length] [words per turn]");
    const int n_prompt = argc > 3 ? atoi(argv[3]) : 1024;
    const int n_timed = argc > 4 ? atoi(argv[4]) : 40;
    const int n_warm = 3, turns = 3;
    report = fopen("result-speed.txt", "w");
    // as in the chat
    set_env("ATE_ATTN", "1");
    set_env("ATE_PACK", "1");
    set_env("ATE_SHORTCUT", "1");

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    say("Loading the model. This can take a minute or two.\n");
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) fail("the model did not load");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const int n_all = n_prompt + n_warm + n_timed;
    std::vector<llama_token> toks;
    if (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) {  // tiny test model without a word list
        std::mt19937 rng(1);
        for (int i = 0; i < n_all; ++i) toks.push_back(rng() % n_vocab);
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
        for (int i = 0; i < n_all; ++i) toks.push_back(once[i % n]);
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = n_all + 64;
    cp.n_batch = 512;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("no memory for the conversation");

    llama_batch batch = llama_batch_init(512, 0, 1);
    auto decode = [&](int first, int n, bool scores) {
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.token[j] = toks[first + j];
            batch.pos[j] = first + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = scores && j == n - 1;
        }
        if (llama_decode(ctx, batch)) fail("the model did not run");
        llama_synchronize(ctx);
    };

    // threads that stay alive between words, as in the chat
    ggml_threadpool * pool = nullptr;
    auto use_threads = [&](int n) {
        if (pool) {
            llama_detach_threadpool(ctx);
            ggml_threadpool_free(pool);
        }
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n);
        pool = ggml_threadpool_new(&tpp);
        if (!pool) fail("the threads did not start");
        llama_attach_threadpool(ctx, pool, pool);
        llama_set_n_threads(ctx, n, n);
    };

    say("Reading the prompt (%d words).\n", n_prompt);
    use_threads(8);
    for (int i = 0; i < n_prompt; i += 512) decode(i, std::min(512, n_prompt - i), false);
    for (int i = 0; i < n_warm; ++i) decode(n_prompt + i, 1, true);  // makes the packed copies

    std::vector<Setting> settings;
    for (int threads : {4, 6, 7, 8}) {
        for (int ahead : {0, 1024, 4096}) settings.push_back({threads, ahead, {}, 0});
    }
    const int n_set = (int) settings.size();
    // scores of every timed word: first run of each thread count without read-ahead
    std::vector<std::vector<float>> reference(n_set / 3);

    say("Timing %d settings, %d turns each.\n", n_set, turns);
    for (int turn = 0; turn < turns; ++turn) {
        for (int k = 0; k < n_set; ++k) {
            const int i = turn % 2 ? n_set - 1 - k : k;  // every other turn backwards
            Setting & s = settings[i];
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, n_prompt, -1)) fail("could not go back to the end of the prompt");
            ate::read_ahead = s.ahead;
            use_threads(s.threads);
            for (int w = 0; w < n_warm; ++w) decode(n_prompt + w, 1, true);
            std::vector<float> & ref = reference[i / 3];
            const bool make_ref = ref.empty() && s.ahead == 0;
            std::vector<double> ms;
            for (int w = 0; w < n_timed; ++w) {
                const int64_t start = llama_time_us();
                decode(n_prompt + n_warm + w, 1, true);
                ms.push_back((llama_time_us() - start) / 1000.0);
                const float * l = llama_get_logits_ith(ctx, 0);
                if (make_ref) {
                    ref.insert(ref.end(), l, l + n_vocab);
                } else {
                    const float * r = &ref[(size_t) w * n_vocab];
                    for (int v = 0; v < n_vocab; ++v) s.worst = std::max(s.worst, (double) std::fabs(r[v] - l[v]));
                }
            }
            s.ms.insert(s.ms.end(), ms.begin(), ms.end());
            say("  turn %d of %d, %d threads, read-ahead %4d: %.1f ms a word\n", turn + 1, turns, s.threads, s.ahead, average(ms));
        }
    }

    // how much the thread counts differ among themselves, without read-ahead
    long same = 0, places = 0;
    for (const std::vector<float> & ref : reference) {
        for (int w = 0; w < n_timed; ++w) {
            const float * a = &reference.back()[(size_t) w * n_vocab];
            const float * b = &ref[(size_t) w * n_vocab];
            same += std::max_element(a, a + n_vocab) - a == std::max_element(b, b + n_vocab) - b;
            ++places;
        }
    }

    say("\nTIME FOR ONE WORD (ms)\n");
    say("  threads  read-ahead   typical   average   slowest 5%%   words a second   score change\n");
    int best = 0;
    for (int i = 0; i < n_set; ++i) {
        const Setting & s = settings[i];
        if (average(s.ms) < average(settings[best].ms)) best = i;
        say("  %7d  %10d   %7.1f   %7.1f   %10.1f   %14.2f   %12.5f\n", s.threads, s.ahead, at(s.ms, 0.5),
            average(s.ms), at(s.ms, 0.95), 1000.0 / average(s.ms), s.worst);
    }
    say("\n  fastest on average: %d threads, read-ahead %d\n", settings[best].threads, settings[best].ahead);
    say("  the chat now uses: 8 threads, read-ahead 0\n");
    say("  same most likely next word across thread counts: %ld of %ld\n", same, places);
    say("  (score change: against the same thread count without read-ahead; 0 means identical)\n");

    llama_batch_free(batch);
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(ctx);
    llama_model_free(model);
    if (report) fclose(report);
    return 0;
}
