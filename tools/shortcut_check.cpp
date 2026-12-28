// Would a first look through a small copy of the word table miss words that the full calculation picks?
//
// The model answers some prompts. At every word it writes, the values that go into the word table are kept.
// Then, for each of them: all words are scored in full (the reference), and also with an 8-bit and a 4-bit
// copy of the table. The best K words by the rough score form the shortlist that would be scored in full,
// so a word the chat could pick that is not on the shortlist is a difference.
//
//   ate-shortcut-check model.gguf prompts.txt [words per prompt] [dump file]
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"

#ifdef _WIN32
#define seek64 _fseeki64
#else
#define seek64 fseeko
#endif

static const int THREADS = 8;
static const int N_SELF_CHECK = 5;

// the result goes to the window and into result-shortcut.txt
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
    }
}

[[noreturn]] static void fail(const char * what) {
    printf("FAILED: %s\n", what);
    exit(1);
}

struct Position {
    std::vector<float> h;       // what goes into the word table
    std::vector<float> scores;  // llama.cpp's own scores, kept for the first few only
};

static std::vector<Position> write_answers(const char * model_path, const std::vector<std::string> & prompts, int n_words) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) fail("the model did not load");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd = llama_model_n_embd(model);

    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_threads = THREADS;
    cp.n_threads_batch = THREADS;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("no memory for the conversation");

    std::vector<Position> out;
    for (size_t p = 0; p < prompts.size(); ++p) {
        const std::string text =
            "<|start|>system<|message|>You are a helpful assistant.\n\nReasoning: low\n\n# Valid channels: analysis, "
            "commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>" +
            prompts[p] + "<|end|><|start|>assistant";
        std::vector<llama_token> toks(text.size() * 4 + 8);  // a small word list may need several per byte
        const int n = llama_tokenize(vocab, text.data(), (int) text.size(), toks.data(), (int) toks.size(), false, true);
        if (n <= 0 || n > 3000) fail("a prompt could not be split into words");
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int i = 0; i < n; i += 512) {
            if (llama_decode(ctx, llama_batch_get_one(&toks[i], std::min(512, n - i)))) fail("reading a prompt failed");
        }
        for (int w = 0; w < n_words; ++w) {
            const float * h = llama_get_embeddings_ith(ctx, -1);
            const float * l = llama_get_logits_ith(ctx, -1);
            if (!h || !l) fail("llama.cpp gave no values for a word");
            Position pos;
            pos.h.assign(h, h + n_embd);
            if ((int) out.size() < N_SELF_CHECK) pos.scores.assign(l, l + n_vocab);
            out.push_back(std::move(pos));

            llama_token best = (llama_token) (std::max_element(l, l + n_vocab) - l);
            char piece[64];
            const int len = llama_token_to_piece(vocab, best, piece, sizeof(piece), 0, true);
            const bool end_of_part = len > 0 && std::string(piece, len) == "<|end|>";  // the answer continues
            if (llama_vocab_is_eog(vocab, best) && !end_of_part) break;
            if (llama_decode(ctx, llama_batch_get_one(&best, 1))) fail("writing a word failed");
        }
        printf("prompt %d of %d answered, %d words so far\n", (int) p + 1, (int) prompts.size(), (int) out.size());
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

// one table (full or a small copy) and the graph that scores every word with it
struct Table {
    ggml_context * ctx = nullptr;
    ggml_tensor * w = nullptr, * x = nullptr, * y = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_cplan plan;
    std::vector<uint8_t> work;
    double us = 0;

    void create(ggml_type type, int n_embd, int n_vocab) {
        const size_t mem = ggml_row_size(type, n_embd) * (size_t) n_vocab + (size_t) (n_embd + n_vocab) * sizeof(float) + (16 << 20);
        ctx = ggml_init({ mem, nullptr, false });
        if (!ctx) fail("no memory for a word table");
        w = ggml_new_tensor_2d(ctx, type, n_embd, n_vocab);
        ggml_set_name(w, "output.weight");
        x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        y = ggml_mul_mat(ctx, w, x);
    }

    void finish() {
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        plan = ggml_graph_plan(graph, THREADS, nullptr);
        work.resize(plan.work_size + 64);
        plan.work_data = work.data();
    }

    const float * score(const std::vector<float> & h) {
        memcpy(x->data, h.data(), h.size() * sizeof(float));
        const int64_t start = ggml_time_us();
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) fail("scoring failed");
        us += (double) (ggml_time_us() - start);
        return (const float *) y->data;
    }
};

// reads the output table from the model file into full, and writes the two small copies of it
static void read_tables(const char * model_path, Table & full, Table & q8, Table & q4) {
    ggml_context * meta = nullptr;
    gguf_context * gguf = gguf_init_from_file(model_path, { true, &meta });
    if (!gguf) fail("the model file could not be read");
    const int64_t id = gguf_find_tensor(gguf, "output.weight");
    if (id < 0) fail("this model has no separate output table");
    const ggml_tensor * info = ggml_get_tensor(meta, "output.weight");
    if (info->type != GGML_TYPE_BF16 && info->type != GGML_TYPE_F32) fail("the output table is not BF16");
    const int n_embd = (int) info->ne[0], n_vocab = (int) info->ne[1];
    if (n_embd % 32) fail("unexpected table width");

    full.create(info->type, n_embd, n_vocab);
    q8.create(GGML_TYPE_Q8_0, n_embd, n_vocab);
    q4.create(GGML_TYPE_Q4_0, n_embd, n_vocab);

    FILE * f = fopen(model_path, "rb");
    if (!f || seek64(f, gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, id), SEEK_SET) != 0 ||
        fread(full.w->data, 1, ggml_nbytes(full.w), f) != ggml_nbytes(full.w)) {
        fail("the output table could not be read");
    }
    fclose(f);

    std::vector<float> rows;
    for (int first = 0; first < n_vocab; first += 1024) {
        const int n = std::min(1024, n_vocab - first);
        rows.resize((size_t) n * n_embd);
        const char * src = (const char *) full.w->data + first * full.w->nb[1];
        if (info->type == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, rows.data(), (int64_t) rows.size());
        } else {
            memcpy(rows.data(), src, rows.size() * sizeof(float));
        }
        for (Table * t : { &q8, &q4 }) {
            ggml_quantize_chunk(t->w->type, rows.data(), (char *) t->w->data + first * t->w->nb[1], 0, n, n_embd, nullptr);
        }
    }
    gguf_free(gguf);
    ggml_free(meta);
    full.finish();
    q8.finish();
    q4.finish();
}

// The words the chat could pick from these scores, and how likely each is, with llama-server's usual
// settings: best 40, then top-p 0.95, then min-p 0.05, then temperature 0.8.
static std::vector<std::pair<int, double>> chat_choices(const float * s, std::vector<int> & order, int n_vocab) {
    const int k = std::min(40, n_vocab);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { return s[a] > s[b]; });
    std::vector<double> p(k);
    double sum = 0;
    for (int i = 0; i < k; ++i) sum += p[i] = std::exp((double) s[order[i]] - s[order[0]]);
    int kept = 0;
    for (double cum = 0; kept < k && cum < 0.95; ++kept) cum += p[kept] / sum;
    while (kept > 1 && p[kept - 1] < 0.05 * p[0]) --kept;
    std::vector<std::pair<int, double>> out;
    double total = 0;
    for (int i = 0; i < kept; ++i) {
        const double q = std::exp(((double) s[order[i]] - s[order[0]]) / 0.8);
        out.push_back({ order[i], q });
        total += q;
    }
    for (auto & c : out) c.second /= total;
    return out;
}

struct Result {
    int top_missed = 0;
    double chat = 0, all = 0;  // summed chance of a different word
};

int main(int argc, char ** argv) {
    if (argc < 3) fail("use: ate-shortcut-check model.gguf prompts.txt [words per prompt] [dump file]");
    const int n_words = argc > 3 ? atoi(argv[3]) : 150;

    std::vector<std::string> prompts;
    FILE * pf = fopen(argv[2], "rb");
    if (!pf) fail("the prompts file is missing");
    for (std::string line;;) {
        const int c = fgetc(pf);
        if (c == '\n' || c == EOF) {
            if (!line.empty()) prompts.push_back(line);
            line.clear();
            if (c == EOF) break;
        } else if (c != '\r') {
            line += (char) c;
        }
    }
    fclose(pf);
    if (prompts.empty()) fail("the prompts file is empty");

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();

    const std::vector<Position> pos = write_answers(argv[1], prompts, n_words);

    printf("making the 8-bit and 4-bit copies of the word table...\n");
    fflush(stdout);
    Table full, q8, q4;
    read_tables(argv[1], full, q8, q4);
    const int n_vocab = (int) full.w->ne[1];

    std::vector<int> sizes = { 1000, 4000, 16000 };
    if (n_vocab <= 16000) sizes = { n_vocab / 16, n_vocab / 4, n_vocab };  // small test models
    Result result[2][3];
    double self_check = 0;
    FILE * dump = argc > 4 ? fopen(argv[4], "wb") : nullptr;

    std::vector<int> order(n_vocab), rank(n_vocab);
    std::vector<double> prob(n_vocab);
    for (Table * t : { &full, &q8, &q4 }) {  // the first call also sets things up: not part of the timing
        t->score(pos[0].h);
        t->us = 0;
    }
    for (size_t i = 0; i < pos.size(); ++i) {
        const float * s = full.score(pos[i].h);
        if (!pos[i].scores.empty()) {
            for (int v = 0; v < n_vocab; ++v) self_check = std::max(self_check, (double) std::fabs(s[v] - pos[i].scores[v]));
        }
        const float top = *std::max_element(s, s + n_vocab);
        double sum = 0;
        for (int v = 0; v < n_vocab; ++v) sum += prob[v] = std::exp((double) s[v] - top);
        const std::vector<std::pair<int, double>> choices = chat_choices(s, order, n_vocab);
        const int best = choices[0].first;

        if (dump) {
            fwrite(s, sizeof(float), n_vocab, dump);
        }
        Table * small[2] = { &q8, &q4 };
        for (int b = 0; b < 2; ++b) {
            const float * r = small[b]->score(pos[i].h);
            if (dump) fwrite(r, sizeof(float), n_vocab, dump);
            const int longest = std::min(sizes.back(), n_vocab);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + longest, order.end(), [&](int x, int y) { return r[x] > r[y]; });
            std::fill(rank.begin(), rank.end(), n_vocab);
            for (int k = 0; k < longest; ++k) rank[order[k]] = k;
            double listed = 0;
            int k = 0;
            for (int z = 0; z < 3; ++z) {
                for (; k < sizes[z]; ++k) listed += prob[order[k]];
                result[b][z].all += std::max(0.0, 1.0 - listed / sum);
                result[b][z].top_missed += rank[best] >= sizes[z];
                for (const auto & c : choices) {
                    if (rank[c.first] >= sizes[z]) result[b][z].chat += c.second;
                }
            }
        }
        if ((i + 1) % 200 == 0) {
            printf("compared %d of %d words\n", (int) i + 1, (int) pos.size());
            fflush(stdout);
        }
    }
    if (dump) fclose(dump);

    const double n = (double) pos.size();
    report = fopen("result-shortcut.txt", "w");
    say("\nWORD-TABLE SHORTCUT CHECK: %d words written by the model, %d entries in the table\n\n", (int) n, n_vocab);
    say("  copy    shortlist   most likely word missed   different words per 1000    per 1000 without\n");
    say("                                                 (usual chat settings)      any chat filters\n");
    for (int b = 0; b < 2; ++b) {
        for (int z = 0; z < 3; ++z) {
            const Result & r = result[b][z];
            say("  %s   %9d   %11d of %-9d   %14.3f   %24.3f\n", b ? "4-bit" : "8-bit", sizes[z], r.top_missed, (int) n,
                   1000.0 * r.chat / n, 1000.0 * r.all / n);
        }
    }
    say("\n  time to score every word, on average: full %.1f ms, 8-bit copy %.1f ms, 4-bit copy %.1f ms\n",
           full.us / n / 1000, q8.us / n / 1000, q4.us / n / 1000);
    say("  self-check, this program's full scores against llama.cpp's: largest difference %.4f%s\n", self_check,
           self_check > 0.5 ? "  <-- TOO LARGE, do not trust the table above" : "");
    if (report) fclose(report);
    return 0;
}
