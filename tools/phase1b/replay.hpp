#pragma once
#include "engine.hpp"

// Words scored per call. {1} is normal replying. {1,2,4,8} also measures guessing ahead (lookup runs),
// which roughly doubles the run.
const vector<int> kWidths = {1};

struct Cell {
    Config config;
    int width;
    vector<double> times[2];
    double overall() const { return (mean(times[0]) + mean(times[1])) / 2; }
    int rows = 0, changes = 0, serial_changes = 0;
    float max_delta = 0;
};

struct Trial {
    Engine & e;
    ofstream replay = output("replay.csv"), patients = output("profile.csv"), table = output("widths.csv");
    vector<Cell> cells;
    vector<Config> configs;
    vector<float> reference;
    Tokens serial;
    vector<Tokens> cases;
    ofstream & result;

    Trial(Engine & engine, ofstream & summary) : e(engine), result(summary) {
        for (int t : {4,8}) for (int mode : {0,1,2,3,4}) {
            configs.push_back({t, mode});
            for (int width : kWidths) {
                Cell c{};
                c.config = {t, mode};
                c.width = width;
                cells.push_back(c);
            }
        }
        replay << "round,sample,config,width,context,verify_ms,setup_ms,compare_ms,attention_hits,packed_hits,gemv_hits,shortcut_hits,"
                  "top1_changes_vs_U8_same_width,top1_changes_vs_serial_U8,max_abs_logit_delta_vs_U8,rss_mib,free_mib,faults_delta,process_read_bytes_delta\n";
        table << "config,width,round1_mean_ms,round2_mean_ms,mean_ms,median_ms,p95_ms,ideal_positions_s,required_emitted_per_call_at_20,"
                 "perfect_budget_left_ms,top1_changes_vs_U8,scored,serial_top1_changes,max_abs_logit_delta\n";
        patients << "config,width,sample,history_ops,history_us,shared_ops,shared_us,expert_ops,expert_us,"
                    "unique_expert_sum,expert_choices,shared_logical_bytes,unique_expert_logical_bytes,attention_hits,packed_hits,gemv_hits,shortcut_hits\n";
    }

    void prepare() {
        e.select({8,0});
        e.make_prefix();
        Tokens input = e.prompt(tasks().front());
        auto ids = output("inputs.txt");
        auto dump = [&](const string & name, const Tokens & data) {
            ids << name;
            for (auto token : data) ids << ' ' << token;
            ids << '\n';
        };
        dump("base", input);
        for (int s=0; s<e.samples; ++s) {
            Tokens t = e.tokens(continuation(s + 1));
            check(t.size() >= 8, "short fixed continuation");
            t.resize(8);
            dump(to_string(s), t);
            cases.push_back(t);
        }
        cout << "Filling " << e.depth << " positions. The initial prompt may take several minutes." << endl;
        double prefill = e.fill(input, 0);
        result << "Initial prefill (U8, after model load): " << prefill << " ms.\n";
        for (auto c : configs) {
            e.select(c);
            for (int w : kWidths) {
                for (int i=0; i<(e.smoke ? 1 : 3); ++i) {
                    e.trim(e.depth);
                    e.decode(cases[i].data(), w, e.depth, true);
                }
                e.trim(e.depth);
                e.decode(cases.front().data(), w, e.depth, true, true);
                check(phase1b.history && phase1b.width == w, "graph width disagrees with request");
                // Preserve useful measurements if this GGUF falls back for some shapes.
                // Inconsistent widths or execution of a disabled kernel are fatal below.
                if (!phase1b.experts || !phase1b.shared || (c.mode && !phase1b.attention)
                    || ((c.mode==2 || c.mode==3) && w==1 && !phase1b.packed) || ((c.mode==2 || c.mode==4) && w>1 && !phase1b.gemv)
                    || (c.mode==4 && w==1 && !phase1b.shortcut)) {
                    result << "CHECK fallback " << c.label() << " w" << w << ": attention hits "
                           << phase1b.attention << ", packed " << phase1b.packed << ", batch GEMV "
                           << phase1b.gemv << ", shortcut " << phase1b.shortcut << ", expert ops " << phase1b.experts << ". See profile.csv." << endl;
                }
            }
            cout << c.label() << " warmed and checked." << endl;
        }
    }

    void profile(const Cell & c, int i) {
        e.select(c.config);
        e.trim(e.depth);
        e.decode(cases[i].data(), c.width, e.depth, true, true);
        auto & p = phase1b;
        patients << c.config.label() << ',' << c.width << ',' << i << ',' << p.history << ',' << p.history_us
                 << ',' << p.shared << ',' << p.projection_us << ',' << p.experts << ',' << p.expert_us
                 << ',' << p.unique << ',' << p.selections << ',' << p.shared_bytes << ',' << p.expert_bytes
                 << ',' << p.attention << ',' << p.packed << ',' << p.gemv << ',' << p.shortcut << '\n';
    }

    // One 8-position serial reference and one matched U8 call per width on exactly
    // the same prefix. All comparisons and KV manipulation are outside the timer.
    void oracle(const Tokens & input) {
        e.select({8,0});
        e.trim(e.depth);
        serial.clear();
        for (int j=0; j<8; ++j) {
            e.decode(input.data()+j, 1, e.depth+j, true);
            serial.push_back(e.greedy(0));
        }
        reference.resize(15 * size_t(e.nv));
        for (int w : kWidths) {
            e.trim(e.depth);
            e.decode(input.data(), w, e.depth, true);
            for (int j=0; j<w; ++j) {
                const float * row = e.scores(j);
                copy_n(row, e.nv, reference.data() + (w-1+j)*size_t(e.nv));
            }
        }
    }

    void sample(Cell & c, int round, int i) {
        int w = c.width;
        auto setup = Clock::now();
        e.select(c.config);
        e.trim(e.depth);
        Usage start;
        double setup_ms = elapsed(setup);
        double ms = e.decode(cases[i].data(), w, e.depth, true);
        Usage end;
        auto check_start = Clock::now();
        check(phase1b.width == w, "wrong effective verifier width");
        const int mode = c.config.mode;
        check((mode || phase1b.attention == 0) && (mode >= 2 || (!phase1b.packed && !phase1b.gemv)) &&
              (mode != 3 || w == 1 || !phase1b.gemv) && (w == 1 || !phase1b.packed) && ((mode == 4 && w == 1) || !phase1b.shortcut), "kernel dispatch mismatch");
        int changed = 0, different = 0;
        float largest = 0;
        for (int j=0; j<w; ++j) {
            const float * r = reference.data() + (w-1+j)*size_t(e.nv);
            const float * a = e.scores(j);
            int best = 0, orig = 0;
            for (int k=0; k<e.nv; ++k) {
                float d = fabsf(r[k] - a[k]);
                check(isfinite(d), "nonfinite logit");
                largest = max(largest, d);
                if (r[k] > r[orig]) orig = k;
                if (a[k] > a[best]) best = k;
            }
            changed += best != orig;
            different += best != serial[j];
        }
        double compare = elapsed(check_start);
        c.times[round].push_back(ms);
        c.rows += w;
        c.changes += changed;
        c.serial_changes += different;
        c.max_delta = max(c.max_delta, largest);
        replay << round+1 << ',' << i << ',' << c.config.label() << ',' << w << ',' << e.depth << ',' << ms
               << ',' << setup_ms << ',' << compare << ',' << phase1b.attention << ',' << phase1b.packed << ',' << phase1b.gemv << ',' << phase1b.shortcut
               << ',' << changed << ',' << different << ',' << largest;
        end.write(replay, start);
        replay << '\n';
    }

    void run() {
        prepare();
        for (int round=0; round<2; ++round) {
            for (int i=0; i<e.samples; i++) {
                oracle(cases[i]);
                const int n_config = (int) configs.size();
                for (int k=0; k<n_config; ++k) {
                    int group = round ? n_config-1-k : k;
                    // Each matched pair has the opposite order of modes and widths.
                    const int n_width = (int) kWidths.size();
                    for (int j=0; j<n_width; ++j) {
                        int offset = ((round ? n_width-1-j : j) + i) % n_width;
                        sample(cells[group*n_width + offset], round, i);
                    }
                }
                replay.flush();
                cout << "Replay " << round+1 << "/2, sample " << i+1 << '/' << e.samples << endl;
            }
        }
        // Collect component timings separately so node synchronization never
        // contaminates the 20 tok/s decision or the thread selection.
        cout << "Profiling expert routing and shared weights..." << endl;
        for (auto & c : cells) {
            for (int i=0; i<(e.smoke ? 1 : 5); ++i) profile(c, i);
            vector<double> v = c.times[0];
            v.insert(v.end(), c.times[1].begin(), c.times[1].end());
            double ms = c.overall();
            table << c.config.label() << ',' << c.width << ',' << mean(c.times[0]) << ',' << mean(c.times[1])
                  << ',' << ms << ',' << percentile(v,.5) << ',' << percentile(v,.95)
                  << ',' << c.width * 1000 / ms << ',' << ms / 50 << ',' << 50*c.width-ms
                  << ',' << c.changes << ',' << c.rows << ',' << c.serial_changes << ',' << c.max_delta << endl;
        }
        patients.flush();
        result << "\nFixed replay: ms per verifier call (average of both rounds).\n"
               << "U=upstream, A=attention, P=attention+packing and ATE batches, F=packed singles with upstream batch math.\n"
               << "S=P plus the word-table shortcut on single positions. Batches in S are the same as P.\n"
               << "Threads follow the letter. Only the output tests below measure generated tokens.\n";
        for (auto c : configs) {
            result << c.label() << ": ";
            for (const auto & row : cells) if (row.config.label() == c.label())
                result << " w" << row.width << "=" << row.overall() << "ms";
            result << '\n';
        }
        for (int w : kWidths) {
            auto & c = best(w, false);
            result << "w" << w << " fastest " << c.config.label() << " needs " << c.overall()/50
                   << " emitted tokens/call for 20. Perfect drafts leave " << 50*w-c.overall()
                   << " ms/call for all other work. Changed top tokens vs U8: " << c.changes << '/' << c.rows << ".\n";
        }
        result.flush();
    }

    const Cell & best(int w, bool upstream) const {
        const Cell * winner = nullptr;
        for (auto & c : cells) {
            if (c.width != w || (upstream && c.config.mode != 0)) continue;
            if (!winner || c.overall() < winner->overall()) winner = &c;
        }
        check(winner, "missing verifier result");
        return *winner;
    }
};
