#pragma once
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif
#include "llama.h"
#include "probe.hpp"
#include "prompts.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

using namespace std;
using Tokens = vector<llama_token>;
using Clock = chrono::steady_clock;
using Stamp = Clock::time_point;
inline double elapsed(Stamp start) {
    return chrono::duration<double, milli>(Clock::now() - start).count();
}
inline void check(bool ok, const string & detail) {
    if (!ok) throw runtime_error(detail);
}
inline double mean(const vector<double> & v) {
    check(!v.empty(), "no timing samples");
    return accumulate(v.begin(), v.end(), 0.0) / v.size();
}
inline double percentile(vector<double> v, double q) {
    sort(v.begin(), v.end());
    return v.at(size_t(ceil(q * v.size())) - 1);
}
inline ofstream output(const char * name) {
    ofstream f;
    f.exceptions(ios::badbit | ios::failbit);
    f.open(name);
    f << fixed << setprecision(6);
    return f;
}

struct Usage {
    int64_t rss = -1, faults = -1, reads = -1, free_mb = -1;
    Usage() {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS pm{};
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof pm)) {
            rss = pm.WorkingSetSize / 1048576;
            faults = pm.PageFaultCount;
        }
        IO_COUNTERS io{};
        if (GetProcessIoCounters(GetCurrentProcess(), &io)) reads = io.ReadTransferCount;
        MEMORYSTATUSEX ram{};
        ram.dwLength = sizeof ram;
        if (GlobalMemoryStatusEx(&ram)) free_mb = ram.ullAvailPhys / 1048576;
#endif
    }
    void write(ostream & out, const Usage & start) const {
        out << ',' << rss << ',' << free_mb << ',' << (faults < 0 ? -1 : faults - start.faults)
            << ',' << (reads < 0 ? -1 : reads - start.reads);
    }
};

struct Config {
    int threads, mode;
    string label() const { return string(1, "UAPFS"[mode]) + to_string(threads); }
};

struct Engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t kv = nullptr;
    int nv = 0, layers = 0;
    bool smoke;
    int depth, samples, limit, prefix;
    Config current{0, 0};
    Tokens background;

    explicit Engine(bool small) : smoke(small), depth(small ? 64 : 4096), samples(small ? 3 : 30),
                                  limit(small ? 12 : 1024), prefix(small ? 32 : 3072) {}
    ~Engine() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        llama_backend_free();
    }

    void load(const char * path) {
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        model = llama_model_load_from_file(path, mp);
        check(model, "cannot open GGUF (see runtime.log)");
        vocab = llama_model_get_vocab(model);
        nv = llama_vocab_n_tokens(vocab);
        layers = llama_model_n_layer(model);
        check(smoke || (nv == 201088 && layers == 24), "unexpected GPT-OSS 20B dimensions");
        auto cp = llama_context_default_params();
        cp.n_ctx = depth < 512 ? 512 : 5632;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_threads = cp.n_threads_batch = 8;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.swa_full = true;  // preserve the whole prefix when deleting candidate suffixes
        cp.offload_kqv = false;
        cp.op_offload = false;
        ctx = llama_init_from_model(model, cp);
        check(ctx, "context allocation failed");
        kv = llama_get_memory(ctx);
        check(kv && llama_n_ubatch(ctx) >= 8 && llama_n_batch(ctx) >= 8 &&
              int(llama_n_ctx(ctx)) >= depth + limit + 8, "insufficient KV/batch capacity");
        char desc[512] = {};
        llama_model_desc(model, desc, sizeof desc);
        auto file = output("settings.txt");
        file << "ATE Phase 1B / " << (smoke ? "SMOKE TEST ONLY" : "GPT-OSS 20B") << "\n"
             << "llama.cpp " << ATE_REV << " + ATE patch " << ATE_PATCH << "\n"
             << "Compiler " << __VERSION__ << " C++17 Release x86_64 AVX2 FMA F16C BMI2, OpenMP off\n"
             << desc << ", layers " << layers << ", vocabulary " << nv << ", model tensor bytes " << llama_model_size(model)
             << "\nCPU only, mmap, flash attention enabled, full SWA storage, F16 KV, greedy, single sequence\n"
             << "context " << llama_n_ctx(ctx) << ", batch " << llama_n_batch(ctx) << ", microbatch " << llama_n_ubatch(ctx)
             << ", filled " << depth << ", samples per round " << samples << ", max generated " << limit << "\n"
             << "Language filter off. Modes U A P F score every word exactly. Mode S: word-table shortcut on single "
                "positions, best " << (smoke ? 64 : 4000) << " scored in full, the rest roughly. Matched threads for decode and batch.\n"
             << "No DRAM counters, effective clocks or SSD-only byte counts. Process counters include OS activity.\n";
    }

    void select(Config c) {
        if (c.threads != current.threads) {
            llama_set_n_threads(ctx, c.threads, c.threads);
            check(llama_n_threads(ctx) == c.threads && llama_n_threads_batch(ctx) == c.threads, "thread setting ignored");
        }
        current = c;
        phase1b = Probe{};
        phase1b.mode = c.mode;
    }

    Tokens tokens(const string & text, bool special = false) const {
        vector<llama_token> out(4 * text.size() + 64);
        int n = llama_tokenize(vocab, text.data(), (int) text.size(), out.data(), (int) out.size(), false, special);
        check(n > 0, "tokenization failed");
        out.resize(n);
        return out;
    }

    string piece(llama_token t) const {
        char buf[512];
        int len = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        if (len < 0) {
            string long_piece(-len, char(0));
            check(llama_token_to_piece(vocab, t, long_piece.data(), -len, 0, true) == -len, "invalid token piece");
            return long_piece;
        }
        return string(buf, len);
    }

    void trim(int pos) {
        check(llama_memory_seq_rm(kv, 0, pos, -1), "KV rollback failed");
        check(llama_memory_seq_pos_max(kv, 0) == pos-1, "unexpected KV position after rollback");
    }

    double decode(const llama_token * input, int n, int pos, bool all, bool profile = false) {
        llama_pos positions[512];
        int8_t logits[512];
        check(n > 0 && n <= 512, "bad batch width");
        for (int i=0; i<n; i++) {
            positions[i] = pos+i;
            logits[i] = all || i == n-1;
        }
        llama_batch batch{};
        batch.n_tokens = n;
        batch.token = const_cast<llama_token *>(input);
        batch.pos = positions;
        batch.logits = logits;
        phase1b = Probe{};
        phase1b.mode = current.mode;
        phase1b.profile = profile;
        auto start = Clock::now();
        int status = llama_decode(ctx, batch);
        llama_synchronize(ctx);
        double ms = elapsed(start);
        phase1b.profile = false;
        check(status == 0 && llama_memory_seq_pos_max(kv, 0) == pos+n-1, "decode failed or KV position mismatch");
        return ms;
    }

    const float * scores(int i) {
        const float * r = llama_get_logits_ith(ctx, i);
        check(r, "missing logits");
        return r;
    }

    llama_token greedy(int i) {
        const float * r = scores(i);
        auto best = max_element(r, r + nv);
        check(isfinite(*best), "invalid winning logit");
        return llama_token(best - r);
    }

    Tokens task_tail(const Task & task) const {
        return tokens("\n" + task.request + (task.name.find("edit") == 0 ? "\n" + module_text() : "") +
                             "<|end|><|start|>assistant", true);
    }

    void make_prefix() {
        // Token counts depend on the GGUF tokenizer. Plan the shared KV boundary
        // from the longest request before prefill, never truncate a task suffix.
        if (!smoke || depth == 4096) {
            int longest = 0;
            for (const auto & task : tasks()) longest = max(longest,int(task_tail(task).size()));
            check(longest < depth, "request exceeds the entire context");
            prefix = min(prefix, ((depth-longest)/512)*512);
            check(prefix > 0, "insufficient space for shared background data");
            cout << "Checked all prompt lengths. Shared prefix " << prefix
                 << ", largest request " << longest << " tokens." << endl;
        }
        string system = "<|start|>system<|message|>You are a helpful assistant.\n"
                        "Reasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message."
                        "<|end|><|start|>user<|message|>The following is background data. Use only if relevant.\n";
        background = tokens(system, true);
        string data;
        for (int i = 0; (int) background.size() < depth; i += 40) {
            data.clear();
            for (int j = i; j < i + 40; ++j)
                data += "Day " + to_string(j) + " region " + to_string(j % 9 + 1) + " received " + to_string(j * 3 + 9)
                     + " orders. The morning report was checked by the local team.\n";
            Tokens more = tokens(data);
            background.insert(background.end(), more.begin(), more.end());
        }
        background.resize(depth);
    }

    Tokens prompt(const Task & task) const {
        if (smoke && depth < 4096) {
            Tokens result = background;
            result.back() = 50 + task.name.back() % 20;
            return result;
        }
        Tokens tail = task_tail(task);
        check((int) tail.size() <= depth - prefix, "request too long for prompt slot");
        Tokens result = background;
        result.resize(depth - tail.size());
        result.insert(result.end(), tail.begin(), tail.end());
        return result;
    }

    double fill(const Tokens & input, int begin) {
        auto start = Clock::now();
        for (int i = begin; i < (int)input.size(); i += 512)
            decode(input.data()+i, min(512, (int) input.size()-i), i, false);
        return elapsed(start);
    }
};
