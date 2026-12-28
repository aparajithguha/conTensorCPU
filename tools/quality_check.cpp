// What do 8-bit and 4-bit attention weights (ATE_ATTN_BITS, made in memory) cost in answers, and what
// do they buy in speed? Three setups answer the same ten tasks, greedily:
//   today   as the chat runs now
//   8-bit, 4-bit   the same, with a smaller copy of the attention weights
// and each is also asked, at every word of today's answer, which word it would have written there.
//
//   ate-quality-check model.gguf [longest answer in words] [number of tasks]
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "ate_hooks.h"  // ggml_ate_set_attn_bits
#include "ggml-cpu.h"
#include "llama.h"
#include "phase1b/prompts.hpp"  // the ten tasks

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// the summary goes to the window and into result-compare.txt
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

static const char * const NAME[3] = {"today", "8-bit", "4-bit"};
static const int BITS[3] = {0, 8, 4};

// the part of the text the chat would show: what follows the last "final" marker
static std::string shown(const std::string & text) {
    const std::string mark = "<|channel|>final<|message|>";
    const size_t at = text.rfind(mark);
    if (at == std::string::npos) return "";
    std::string s = text.substr(at + mark.size());
    const size_t end = s.find("<|");
    return end == std::string::npos ? s : s.substr(0, end);
}

// the code of an answer: inside the first ``` fence if there is one, without blank lines at the ends
static std::string code_of(const std::string & answer) {
    std::string s = answer;
    const size_t open = s.find("```");
    if (open != std::string::npos) {
        const size_t first = s.find('\n', open);
        const size_t close = first == std::string::npos ? std::string::npos : s.find("\n```", first);
        if (close != std::string::npos) s = s.substr(first + 1, close - first - 1);
    }
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    while (!s.empty() && s.front() == '\n') s.erase(s.begin());
    return s;
}

int main(int argc, char ** argv) {
    if (argc < 2) fail("use: ate-quality-check model.gguf [longest answer] [number of tasks]");
    const int cap = argc > 2 ? atoi(argv[2]) : 1200;
    std::vector<Task> work = tasks();
    if (argc > 3) work.resize(std::min<size_t>(work.size(), atoi(argv[3])));
    report = fopen("result-compare.txt", "w");
    FILE * answers = fopen("answers-compare.txt", "w");
    if (!report || !answers) fail("cannot write here");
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
    const bool words = llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_NONE;  // not so for the tiny test model

    std::vector<std::vector<llama_token>> prompts;
    std::mt19937 rng(1);
    for (const Task & task : work) {
        std::vector<llama_token> p;
        if (words) {
            const std::string text =
                "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
                "Knowledge cutoff: 2024-06\n\nReasoning: medium\n\n"
                "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
                "<|start|>user<|message|>" + task.request + (task.name.rfind("edit", 0) == 0 ? "\n" + module_text() : "") +
                "<|end|><|start|>assistant";
            p.resize(text.size() + 8);
            const int n = llama_tokenize(vocab, text.data(), (int) text.size(), p.data(), (int) p.size(), false, true);
            if (n <= 0) fail("a task could not be split into words");
            p.resize(n);
        } else {
            for (int i = 0; i < 80; ++i) p.push_back(rng() % n_vocab);
        }
        prompts.push_back(p);
    }

    size_t longest = 0;
    for (const auto & p : prompts) longest = std::max(longest, p.size());
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (longest + cap + 64);
    cp.n_batch = 512;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("no memory for the conversation");
    // threads that stay alive between words, as in the chat
    ggml_threadpool_params tpp = ggml_threadpool_params_default(8);
    ggml_threadpool * pool = ggml_threadpool_new(&tpp);
    if (!pool) fail("the threads did not start");
    llama_attach_threadpool(ctx, pool, pool);

    llama_batch batch = llama_batch_init(512, 0, 1);
    // reads tok[0, n) at positions from pos; scores: for every word (all) or for the last one only
    auto decode = [&](const llama_token * tok, int n, int pos, bool all) {
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.token[j] = tok[j];
            batch.pos[j] = pos + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = all || j == n - 1;
        }
        if (llama_decode(ctx, batch)) fail("the model did not run");
        llama_synchronize(ctx);
    };
    auto start_over = [&](const std::vector<llama_token> & p) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t i = 0; i < p.size(); i += 512) {
            decode(p.data() + i, (int) std::min<size_t>(512, p.size() - i), (int) i, false);
        }
    };
    auto best_word = [&](int i) {
        const float * l = llama_get_logits_ith(ctx, i);
        return (llama_token) (std::max_element(l, l + n_vocab) - l);
    };
    auto piece = [&](llama_token t) {
        char buf[256];
        const int n = words ? llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true) : 0;
        return std::string(buf, n > 0 ? n : 0);
    };

    double seconds[3] = {};
    long written[3] = {}, agree[3] = {}, asked = 0;
    int finished[3] = {}, exact[3] = {}, same_answer[3] = {}, edits = 0;

    for (size_t t = 0; t < work.size(); ++t) {
        const std::string & name = work[t].name;
        const std::vector<llama_token> & prompt = prompts[t];
        const std::string wanted = code_of(expected_edit(name));
        const bool is_edit = name.rfind("edit", 0) == 0;
        edits += is_edit;
        say("\nTask %d of %d: %s\n", (int) t + 1, (int) work.size(), name.c_str());
        fprintf(answers, "\n==================== %s ====================\n%s\n", name.c_str(), work[t].request.c_str());

        std::vector<llama_token> today;
        std::string today_shown;
        for (int s = 0; s < 3; ++s) {
            ggml_ate_set_attn_bits(BITS[s]);
            start_over(prompt);
            std::vector<llama_token> out;
            std::string text;
            llama_token next = best_word(-1);  // -1: the last word of the prompt
            bool done = false;
            int64_t begin = llama_time_us();
            while (true) {
                if (words && llama_vocab_is_eog(vocab, next)) {
                    done = true;
                    break;
                }
                out.push_back(next);
                text += piece(next);
                if ((int) out.size() >= cap) break;
                decode(&next, 1, (int) (prompt.size() + out.size() - 1), false);
                next = best_word(0);
            }
            const double spent = (llama_time_us() - begin) / 1e6;
            const long timed = out.empty() ? 0 : (long) out.size() - 1;  // the first word came with the prompt
            seconds[s] += spent;
            written[s] += timed;
            const std::string answer = shown(text);
            const bool complete = done && !answer.empty();
            const bool right = is_edit && code_of(answer) == wanted;
            finished[s] += complete;
            exact[s] += right;
            if (s == 0) {
                today = out;
                today_shown = answer;
            }
            same_answer[s] += answer == today_shown;
            say("  %s: %4d words, %5.1f a second%s%s\n", NAME[s], (int) out.size(), spent > 0 ? timed / spent : 0.0,
                complete ? "" : ", not finished", is_edit ? (right ? ", edit exact" : ", edit NOT exact") : "");
            fprintf(answers, "\n---------- %s: %s ----------\n%s\n", name.c_str(), NAME[s],
                    answer.empty() ? "(no final answer)" : answer.c_str());
            fflush(answers);
        }

        // at every word of today's answer: which word would each setup write there?
        if (today.empty()) continue;
        asked += (long) today.size();
        for (int s = 0; s < 3; ++s) {
            ggml_ate_set_attn_bits(BITS[s]);
            start_over(prompt);
            long hit = best_word(-1) == today[0];
            for (size_t i = 0; i + 1 < today.size(); i += 64) {
                const int n = (int) std::min<size_t>(64, today.size() - 1 - i);
                decode(today.data() + i, n, (int) (prompt.size() + i), true);
                for (int j = 0; j < n; ++j) hit += best_word(j) == today[i + j + 1];
            }
            agree[s] += hit;
            say("  %s: same next word as today's answer at %ld of %d places\n", NAME[s], hit, (int) today.size());
        }
    }

    say("\n\nSUMMARY (%d tasks)\n", (int) work.size());
    say("  setup   words a second   same next word   finished   exact edits   same final answer\n");
    for (int s = 0; s < 3; ++s) {
        say("  %-5s   %14.2f   %13.1f%%   %5d/%-2d   %7d/%-3d   %11d/%d\n", NAME[s],
            seconds[s] > 0 ? written[s] / seconds[s] : 0.0, asked ? 100.0 * agree[s] / asked : 0.0, finished[s],
            (int) work.size(), exact[s], edits, same_answer[s], (int) work.size());
    }
    say("  (the 'today' row of 'same next word' shows how far this measure moves with no change at all)\n");

    llama_batch_free(batch);
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(ctx);
    llama_model_free(model);
    fclose(answers);
    fclose(report);
    return 0;
}
