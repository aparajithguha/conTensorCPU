// Which of ATE's speed-ups apply to a model, and why the others do not. Reads only the header of a GGUF
// file (names, formats and sizes of the tables), so it takes seconds and loads no weights. Nothing here
// goes by the model's name. The conditions are the engine's own; tests/llama/report_check.sh compares
// this report with what the engine says when it runs.
//
//   ate-model-report model.gguf [report-file]     (appends to the report file)
//
// Written for an x86 PC with AVX2 (the NUC). Other processors use other expert layouts.
#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "backends/cpu/attn_decode.hpp"
#include "ggml.h"
#include "gguf.h"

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

struct Model {
    gguf_context * file = nullptr;
    std::string arch;

    // the numbers under <arch>.<key>: one value, or one for each layer
    std::vector<double> numbers(const std::string & key) const {
        std::vector<double> out;
        const int64_t id = gguf_find_key(file, (arch + "." + key).c_str());
        if (id < 0) return out;
        const gguf_type type = gguf_get_kv_type(file, id);
        if (type == GGUF_TYPE_UINT32) out.push_back(gguf_get_val_u32(file, id));
        if (type == GGUF_TYPE_INT32) out.push_back(gguf_get_val_i32(file, id));
        if (type == GGUF_TYPE_UINT64) out.push_back((double) gguf_get_val_u64(file, id));
        if (type == GGUF_TYPE_FLOAT32) out.push_back(gguf_get_val_f32(file, id));
        if (type == GGUF_TYPE_BOOL) out.push_back(gguf_get_val_bool(file, id));
        if (type == GGUF_TYPE_ARRAY) {
            const gguf_type item = gguf_get_arr_type(file, id);
            const void * data = item == GGUF_TYPE_UINT32 || item == GGUF_TYPE_INT32 ? gguf_get_arr_data(file, id) : nullptr;
            for (size_t i = 0; data && i < gguf_get_arr_n(file, id); ++i) out.push_back(((const int32_t *) data)[i]);
        }
        return out;
    }
    double number(const std::string & key, double otherwise) const {
        const std::vector<double> v = numbers(key);
        return v.empty() ? otherwise : *std::max_element(v.begin(), v.end());
    }
    std::string text(const char * key) const {
        const int64_t id = gguf_find_key(file, key);
        return id < 0 || gguf_get_kv_type(file, id) != GGUF_TYPE_STRING ? "" : gguf_get_val_str(file, id);
    }
};

struct Table {
    std::string name;
    ggml_type type;
    int64_t n_col, n_row, n_expert;  // n_expert: 1 for an ordinary table
    double bytes;
};

enum Part { ATTENTION, WORDS, EXPERTS, OTHER, N_PART };
static const char * const PART_NAME[N_PART] = { "attention tables", "word table", "experts", "other tables" };

static bool ends_with(const std::string & s, const char * end) {
    const size_t n = strlen(end);
    return s.size() >= n && s.compare(s.size() - n, n, end) == 0;
}

// ggml keeps these expert and Q4_0 layouts in blocks of 8 rows on AVX2 (ggml-cpu/repack.cpp)
static bool repacked_on_avx2(const Table & t) {
    return (t.type == GGML_TYPE_Q4_0 || t.type == GGML_TYPE_Q4_K || t.type == GGML_TYPE_IQ4_NL || t.type == GGML_TYPE_MXFP4) &&
           t.n_row % 8 == 0;
}
// and reads them one word at a time with the loop that has read-ahead
static bool has_read_ahead_loop(const Table & t) {
    return repacked_on_avx2(t) && t.type != GGML_TYPE_Q4_K;
}
// ggml_ate_gemv: a BF16 table it can multiply at all
static bool ate_bf16(const Table & t) {
    return t.type == GGML_TYPE_BF16 && t.n_expert == 1 && ends_with(t.name, ".weight") && t.n_col * t.n_row >= 65536;
}
static bool packable(const Table & t) { return ate_bf16(t) && t.n_col % 32 == 0; }
static bool shrinkable(const Table & t) { return packable(t) && t.name.find(".attn_") != std::string::npos && t.n_col >= 128; }

static void line(bool yes, const char * what, const std::string & why) {
    say("  %s  %-34s %s\n", yes ? "YES" : "no ", what, why.c_str());
}

static std::string gb(double bytes) {
    char out[32];
    snprintf(out, sizeof(out), "%.2f GB", bytes / 1e9);
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "use: ate-model-report model.gguf [report-file]\n");
        return 2;
    }
    // other files in a model folder are passed over without a word
    FILE * f = fopen(argv[1], "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    char magic[4] = {};
    const bool is_gguf = fread(magic, 1, 4, f) == 4 && memcmp(magic, "GGUF", 4) == 0;
    fclose(f);
    if (!is_gguf) return 3;

    ggml_context * shapes = nullptr;
    Model m;
    gguf_init_params params = { true, &shapes };
    m.file = gguf_init_from_file(argv[1], params);
    if (!m.file) {
        fprintf(stderr, "could not read %s\n", argv[1]);
        return 1;
    }
    m.arch = m.text("general.architecture");

    std::vector<Table> tables;
    double file_bytes = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(m.file); ++i) {
        const char * name = gguf_get_tensor_name(m.file, i);
        const ggml_tensor * t = ggml_get_tensor(shapes, name);
        const double bytes = (double) ggml_nbytes(t);
        file_bytes += bytes;
        tables.push_back({ name, t->type, t->ne[0], t->ne[1], t->ne[2] * t->ne[3], bytes });
    }
    const int64_t tokens_id = gguf_find_key(m.file, "tokenizer.ggml.tokens");
    int64_t n_vocab = tokens_id < 0 ? 0 : (int64_t) gguf_get_arr_n(m.file, tokens_id);
    const int layers = (int) m.number("block_count", 0);
    if (n_vocab == 0) n_vocab = (int64_t) m.number("vocab_size", 0);
    if (m.arch.empty() || m.arch == "clip" || layers == 0) return 3;  // not a language model

    if (argc > 2) report = fopen(argv[2], "a");

    const bool own_word_table = std::any_of(tables.begin(), tables.end(), [](const Table & t) { return t.name == "output.weight"; });
    const double experts = m.number("expert_count", 0), used = m.number("expert_used_count", 0);
    const double share = experts > 0 && used > 0 ? used / experts : 1.0;

    // what is read to write one word: every table once; of the experts only the ones used
    auto part_of = [&](const Table & t) {
        if (t.name == "output.weight" || (!own_word_table && t.name == "token_embd.weight")) return (int) WORDS;
        if (t.n_expert > 1) return (int) EXPERTS;
        return t.name.find(".attn_") != std::string::npos ? (int) ATTENTION : (int) OTHER;
    };
    auto read_bytes = [&](const Table & t) {
        if (t.name == "token_embd.weight" && own_word_table) return 0.0;  // one row of it
        return t.n_expert > 1 ? t.bytes * share : t.bytes;
    };

    double part_bytes[N_PART] = {}, total = 0;
    std::vector<std::string> part_types[N_PART];
    double packed = 0, repacked = 0, moe = 0, ahead_experts = 0, shrunk = 0;
    bool recurrent = false;
    for (const Table & t : tables) {
        if (t.name.find(".ssm") != std::string::npos || t.name.find(".time_") != std::string::npos) recurrent = true;
        const double r = read_bytes(t);
        const bool is_table = t.n_row > 1 || t.n_expert > 1;
        // picture and sound parts are not read while words are written
        const bool sense = t.name.rfind("v.", 0) == 0 || t.name.rfind("mm.", 0) == 0 || t.name.rfind("a.", 0) == 0;
        if (r == 0 || !is_table || sense) continue;
        const int part = part_of(t);
        part_bytes[part] += r;
        total += r;
        const std::string type = ggml_type_name(t.type);
        if (std::find(part_types[part].begin(), part_types[part].end(), type) == part_types[part].end()) part_types[part].push_back(type);
        if (packable(t)) packed += r;
        if (has_read_ahead_loop(t)) ahead_experts += r;
        // experts several words at once: only MXFP4 gives the same numbers that way
        if (t.n_expert > 1 && t.type == GGML_TYPE_MXFP4 && repacked_on_avx2(t)) moe += r;
        if (t.n_expert > 1) repacked += r;
        if (shrinkable(t)) shrunk += r;
    }

    std::string name = m.text("general.name");
    say("\n==================================================================\n");
    say("MODEL: %s (%s), %s of weights, %d layers", name.empty() ? "unnamed" : name.c_str(), m.arch.c_str(), gb(file_bytes).c_str(), layers);
    if (experts > 0) say(", experts %d of %d\n", (int) used, (int) experts);
    else say(", no experts\n");
    say("Read to write one word (weights only): about %s\n", gb(total).c_str());
    for (int p = 0; p < N_PART; ++p) {
        if (part_bytes[p] == 0) continue;
        std::string types;
        for (const std::string & t : part_types[p]) types += (types.empty() ? "" : ", ") + t;
        say("    %-18s %9s   stored as %s\n", PART_NAME[p], gb(part_bytes[p]).c_str(), types.c_str());
    }

    say("Speed-ups that keep the answers:\n");
    // chat history
    {
        const std::vector<double> heads = m.numbers("attention.head_count"), kv = m.numbers("attention.head_count_kv");
        const int n_head = heads.empty() ? 0 : (int) m.number("attention.head_count", 0);
        const int n_kv = kv.empty() ? n_head : (int) m.number("attention.head_count_kv", n_head);
        const int embd = (int) m.number("embedding_length", 0);
        const int dim = (int) m.number("attention.key_length", n_head > 0 ? embd / n_head : 0);
        std::string why;
        if (m.number("attn_logit_softcapping", 0) != 0 || m.number("attention.max_alibi_bias", 0) != 0) {
            why = "its attention adds a limit or bias that this code does not do";
        } else if (n_head > 0 && n_kv > 0 && n_head == n_kv) {
            why = "each attention head has its own history; this needs heads that share it";
        } else if (!ate::attn_decode_supported(dim, n_head, n_kv)) {
            why = "head size or grouping not supported (" + std::to_string(n_head) + " heads, " + std::to_string(n_kv) +
                  " histories, size " + std::to_string(dim) + ")";
        }
        const bool yes = why.empty();
        if (yes) why = std::to_string(n_head / n_kv) + " heads share each history";
        if (yes && recurrent) why += "; its recurrent layers are not covered";
        line(yes, "faster chat-history reading", why);
    }
    // word shortcut: the separate word table, or the input table when the model reuses it
    bool shortcut = false;
    std::string shortcut_why = "no word table found", word_table = own_word_table ? "output.weight" : "token_embd.weight";
    {
        const char * e = getenv("ATE_SHORTCUT_BEST");  // how many words are scored in full
        const int64_t best = e && atoll(e) > 0 ? atoll(e) : 4000;
        const char * bits = getenv("ATE_SHORTCUT_BITS");
        for (const Table & t : tables) {
            if (t.name != word_table) continue;
            const bool one_bit = bits && bits[0] == '1' && t.n_col % 128 == 0;
            const bool wide = t.type == GGML_TYPE_BF16 || t.type == GGML_TYPE_F16 || t.type == GGML_TYPE_Q8_0 || t.type == GGML_TYPE_Q6_K;
            const bool small = t.type == GGML_TYPE_Q5_K || t.type == GGML_TYPE_Q4_K;
            const std::string type = ggml_type_name(t.type);
            if (!wide && !small) shortcut_why = "word table is stored as " + type + ", which it does not handle";
            else if (t.n_row != n_vocab) shortcut_why = "word table does not match the word list";
            else if (t.n_row <= best || t.n_col * t.n_row < 65536) shortcut_why = "word list too small to need it";
            else if (small && !one_bit) shortcut_why = "word table is " + type + ": only the 1-bit first look would help (ATE_SHORTCUT_BITS=1)";
            else if (wide && !one_bit && t.n_col % 32 != 0) shortcut_why = "word table rows are not a multiple of 32 long";
            else {
                shortcut = true;
                shortcut_why = "covers " + gb(t.bytes) + " (" + type + (own_word_table ? ")" : ", the reused input table)") +
                               (t.type == GGML_TYPE_BF16 ? "" : "; not yet checked on a real model of this format");
            }
        }
    }
    // packing (a word table with the shortcut is not packed as well)
    if (shortcut) {
        for (const Table & t : tables) {
            if (t.name == word_table && packable(t)) packed -= t.bytes;
        }
    }
    line(packed > 0, "lossless packing of 16-bit tables",
         packed > 0 ? "covers " + gb(packed) + " of " + gb(total) : "no large BF16 table left to pack (only BF16 can be)");
    line(shortcut, "word-table shortcut", shortcut_why);
    // read-ahead
    {
        const bool yes = packed > 0 || ahead_experts > 0 || shortcut;
        std::string why;
        if (packed > 0) why += "packed tables";
        if (ahead_experts > 0) why += std::string(why.empty() ? "" : ", ") + gb(ahead_experts) + " of 4-bit tables";
        if (shortcut) why += std::string(why.empty() ? "" : ", ") + "word-table first look";
        line(yes, "read-ahead", yes ? "in: " + why : "none of this model's formats has it yet");
    }
    // experts while reading a prompt
    if (repacked > 0) {
        line(moe > 0, "faster prompt reading (experts)",
             moe > 0 ? "covers " + gb(moe) + " of expert tables" : "exact only for MXFP4 experts on this processor");
    } else {
        line(false, "faster prompt reading (experts)", "the model has no experts");
    }
    line(true, "thread count", "any model");

    say("Changes answers (off unless you choose it):\n");
    line(shrunk > 0, "8-bit / 4-bit attention",
         shrunk > 0 ? "covers " + gb(shrunk) + " of attention tables" : "attention tables are not stored as BF16");
    say("'YES' means this model's layout allows it, not that it is faster. Read-ahead and faster prompt\n"
        "reading are not switched on in the chat yet. Tried only on gpt-oss and small stand-in models.\n");

    if (report) fclose(report);
    gguf_free(m.file);
    ggml_free(shapes);
    return 0;
}
