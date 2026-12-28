#pragma once
#include "replay.hpp"

// Prompt lookup with no second model. Search the most recent occurrence of
// the longest suffix of the prefix, including the already emitted anchor.
inline Tokens propose(const Tokens & history, int cap) {
    if (!cap) return {};
    const int n = (int) history.size();
    for (int len = min(16, n-1); len >= 3; --len) {
        for (int j = n-len-1; j >= 0; --j) {
            if (history[j] != history[n-len]) continue;
            if (equal(history.begin()+j, history.begin()+j+len, history.end()-len))
                return Tokens(history.begin()+j+len, history.begin()+min(n,j+len+cap));
        }
    }
    return {};
}

struct Plan {
    Config single, batch;
    int width;
    string name() const {
        return single.label() + (width==1 ? "-plain" : "-" + batch.label() + "-lookup" + to_string(width));
    }
};

struct Answer {
    int copied = -1;
    Tokens ids;
    int proposed = 0, matched = 0, calls = 0, covered = 0, emitted = 0, visible = 0;
    bool stopped = false;
    double ms = 0, verify = 0, rollback = 0, draft = 0, first = 0;
    array<int,9> widths{};
    double rate() const { return ms > 0 ? 1000.0 * emitted/ms : 0; }
};

struct Stats {
    int edits_passed = 0, answered = 0;
    int visible = 0, finished = 0, over20 = 0;
    int count = 0, same = 0, upstream_same = 0, emitted = 0, proposed = 0, accepted = 0, calls = 0;
    double ms = 0;
    vector<double> speeds;
    void add(const Answer & a, bool equal_plain, bool equal_upstream) {
        count++;
        same += equal_plain;
        upstream_same += equal_upstream;
        emitted += a.emitted;
        ms += a.ms;
        proposed += a.proposed;
        accepted += a.matched;
        calls += a.calls;
        speeds.push_back(a.rate());
        edits_passed += a.copied == 1;
        visible += a.visible;
        finished += a.stopped;
        answered += a.stopped && a.visible > 0;
        over20 += a.rate() >= 20;
    }
    double rate() const { return ms > 0 ? 1000.0 * emitted / ms : 0; }
};

struct Generation {
    Trial & trial;
    Engine & e;
    ofstream & report;
    ofstream csv = output("generation.csv"), turns = output("cycles.csv"), answers = output("answers.txt");
    vector<Plan> plans;
    Tokens test_reference;
    map<string, Stats> summary, edits;
    Generation(Trial & t) : trial(t), e(t.e), report(t.result) {
        auto u = t.best(1,true).config;
        auto s = t.best(1,false).config;
        plans.push_back({u,u,1});
        if (u.label() != s.label()) plans.push_back({s,s,1});
        for (bool shortcut : {false, true}) {
            const Cell * pick = nullptr;
            for (const auto & c : t.cells) {
                if (c.width==1 && c.config.mode && (c.config.mode==4) == shortcut && (!pick || c.overall()<pick->overall())) pick = &c;
            }
            check(pick, "missing verifier result");
            if (none_of(plans.begin(), plans.end(), [&](const Plan & x) { return x.single.label() == pick->config.label(); })) {
                plans.push_back({pick->config,pick->config,1});
            }
        }
        for (int w : kWidths) {
            if (w == 1) continue;
            // Tune the batch route independently. Keep one thread count for the
            // entire request. P and F are identical for single-token operations.
            Config b = t.best(w,false).config;
            Config single = s;
            if (single.threads != b.threads) {
                double best = 1e30;
                for (const auto & c : t.cells) if (c.width==1 && c.config.threads == b.threads && c.overall()<best) {
                    single = c.config;
                    best = c.overall();
                }
            }
            plans.push_back({single,b,w});
        }
        // Every lookup run also needs a plain control for its single-token path.
        for (int i=0; i<(int)plans.size(); ++i) {
            auto c = plans[i].single;
            if (none_of(plans.begin(), plans.end(), [&](const Plan & x) {
                return x.width == 1 && c.label() == x.single.label();
            })) plans.push_back({c,c,1});
        }
        csv << "task,plan,shared_cached_tokens,prompt_tokens,prompt_tail_ms,cached_first_token_ms,emitted_after_first,"
               "visible_after_first,stopped_eog,decode_ms,emitted_tok_s,visible_tok_s,total_ms_with_tail,calls,covered_calls,"
               "drafted,accepted,rejected,lookup_ms,verify_ms,rollback_ms,same_as_plain,same_as_upstream,first_diff_vs_upstream,expected_edit_present,"
               "rss_mib,free_mib,faults_delta,process_read_bytes_delta\n";
        turns << "task,plan,call,position,actual_path,width,drafted,accepted,emitted,lookup_ms,verify_ms,rollback_ms,"
                 "attention_hits,packed_hits,gemv_hits,shortcut_hits\n";
    }

    Answer generate(const Tokens & input, const Plan & plan, const string & task, double tail_ms) {
        // The first token comes from the last prefill logit. It is excluded
        // from both the numerator and denominator of steady decode speed.
        Answer a;
        Tokens history = input;
        history.reserve(input.size()+e.limit+8);
        auto before_first = Clock::now();
        llama_token anchor = e.greedy(-1);
        a.first = tail_ms + elapsed(before_first);
        if (!e.smoke && llama_vocab_is_eog(e.vocab, anchor)) {
            a.stopped = true;
            return a;
        }
        history.push_back(anchor);
        a.ids.push_back(anchor);
        ostringstream rows;
        auto start = Clock::now();
        const int cap = e.limit;
        while ((int)a.ids.size() < cap && !a.stopped) {
            const int pos = (int)history.size()-1;
            const int room = cap - (int)a.ids.size();
            auto then = Clock::now();
            Tokens guesses = propose(history, min(plan.width,room)-1);
            // Force both successful and failed guesses on tiny random weights.
            if (e.smoke && task == "edit1" && plan.width>1 && room>=3) {
                const int index = int(a.ids.size());
                guesses = {test_reference.at(index)};
                if (plan.width>=4) guesses.push_back((test_reference.at(index+1)+1)%e.nv);
            }
            double lookup_ms = elapsed(then);
            int n = (int)guesses.size();
            Tokens batch{history.back()};
            batch.insert(batch.end(), guesses.begin(), guesses.end());
            auto path = n ? plan.batch : plan.single;
            e.select(path);
            double verifier = e.decode(batch.data(), n+1, pos, true);
            int accepted = 0, before = (int)a.ids.size();
            for (int j=0; j<=n; ++j) {
                llama_token next = e.greedy(j);
                if (!e.smoke && llama_vocab_is_eog(e.vocab,next)) {
                    a.stopped = true;
                    break;
                }
                a.ids.push_back(next);
                history.push_back(next);
                if (j==n || guesses[j]!=next) break;
                ++accepted;
            }
            auto rollback = Clock::now();
            if (accepted<n) e.trim(pos+1+accepted);
            double rm = elapsed(rollback);
            ++a.calls;
            a.covered += n>0;
            a.proposed += n;
            a.matched += accepted;
            a.widths[n+1]++;
            a.draft += lookup_ms;
            a.verify += verifier;
            a.rollback += rm;
            rows << task << ',' << plan.name() << ',' << a.calls << ',' << pos << ',' << path.label() << ','
                 << n+1 << ',' << n << ',' << accepted << ',' << a.ids.size()-before << ',' << lookup_ms
                 << ',' << verifier << ',' << rm << ',' << phase1b.attention << ',' << phase1b.packed << ',' << phase1b.gemv << ',' << phase1b.shortcut << '\n';
        }
        a.ms = elapsed(start);
        a.emitted = (int)a.ids.size()-1;
        // Harmony channel markers are special tokens. Keep the raw output for
        // reviewing correctness and report answer-only throughput separately.
        string text;
        bool final = false;
        const string marker = "<|channel|>final<|message|>";
        for (int i=0; i<(int)a.ids.size(); ++i) {
            auto word = e.piece(a.ids[i]);
            if (i && final && !llama_vocab_is_control(e.vocab,a.ids[i])) ++a.visible;
            text += word;
            if (text.size() >= marker.size() && text.compare(text.size()-marker.size(),marker.size(),marker)==0)
                final = true;
            if (word == "<|end|>" || word == "<|return|>") final = false;
        }
        if (task.find("edit")==0) {
            auto pos = text.rfind(marker);
            a.copied = pos != string::npos && text.find(expected_edit(task), pos+marker.size()) != string::npos;
        }
        answers << "\n[" << task << " / " << plan.name() << "]\n" << text << "\nids:";
        for (auto t : a.ids) answers << ' ' << t;
        answers << endl;
        turns << rows.str() << flush;
        return a;
    }

    void run() {
        auto prompts = tasks();
        if (e.smoke && e.depth < 4096) prompts.resize(2);
        report << "\nSingle-request greedy generation. Initial " << e.depth-1 << " tokens cached, prompt filled to "
               << e.depth << ". Up to " << e.limit << " tokens including first. TTFT and output in generation.csv.\n";
        map<string, map<string,Answer>> runs;
        for (int i=0; i<(int)prompts.size(); ++i) {
            const Task & task = prompts[i];
            auto input = e.prompt(task);
            // Prefill once per task with identical upstream math for all modes.
            e.select({8,0});
            e.trim(e.prefix);
            double prep = e.fill(Tokens(input.begin(),input.end()-1), e.prefix);
            report << task.name << " shared prefill from " << e.prefix << " to " << e.depth-1 << ": " << prep << " ms.\n";
            answers << "\nTask " << task.name << ": " << task.request << '\n';
            if (i%2) reverse(plans.begin(), plans.end());
            for (const auto & plan : plans) {
                cout << "Generate " << i+1 << '/' << prompts.size() << ' ' << task.name << ' ' << plan.name() << "... " << flush;
                e.select(plan.single);
                e.trim(e.depth-1);
                Usage begin;
                double tail = e.fill(input, e.depth-1);
                Answer a = generate(input, plan, task.name, tail);
                if (e.smoke && i==0 && plan.name()==plans.front().name()) test_reference = a.ids;
                Usage end;
                cout << a.emitted << " tokens, " << a.rate() << " tok/s, " << a.matched << '/' << a.proposed << " drafts accepted" << endl;
                runs[task.name][plan.name()] = a;
                // Log resource counters immediately, join parity after all modes have run.
                resources[{task.name,plan.name()}] = {begin,end};
                tails[{task.name,plan.name()}] = tail;
            }
            if (i%2) reverse(plans.begin(), plans.end());
            auto & group = runs.at(task.name);
            const auto & base = group.at(plans.front().name());
            for (auto & plan : plans) {
                auto key = make_pair(task.name,plan.name());
                auto & a = group.at(plan.name());
                auto & plain = group.at(Plan{plan.single,plan.single,1}.name());
                bool equal_plain = a.ids == plain.ids && a.stopped == plain.stopped;
                bool equal_upstream = a.ids == base.ids && a.stopped == base.stopped;
                int diff = equal_upstream ? -1 : (int) (mismatch(a.ids.begin(),a.ids.end(),base.ids.begin(),base.ids.end()).first - a.ids.begin());
                csv << task.name << ',' << plan.name() << ',' << e.depth-1 << ',' << e.depth << ',' << tails.at(key)
                    << ',' << a.first << ',' << a.emitted << ',' << a.visible << ',' << a.stopped << ',' << a.ms
                    << ',' << a.rate() << ',' << (a.ms>0 ? a.visible*1000/a.ms : 0) << ',' << tails.at(key)+a.ms+(a.first-tails.at(key))
                    << ',' << a.calls << ',' << a.covered << ',' << a.proposed << ',' << a.matched << ',' << a.proposed-a.matched
                    << ',' << a.draft << ',' << a.verify << ',' << a.rollback << ',' << equal_plain << ',' << equal_upstream << ',' << diff << ',' << a.copied;
                resources.at(key).second.write(csv, resources.at(key).first);
                csv << endl;
                summary[plan.name()].add(a, equal_plain, equal_upstream);
                if (i<4) edits[plan.name()].add(a, equal_plain, equal_upstream);
            }
        }
        summarize();
    }
    map<pair<string,string>,pair<Usage,Usage>> resources;
    map<pair<string,string>,double> tails;

    void summarize() {
        report << "Decode includes greedy scoring, lookup, verification and rollback. Excludes the first token and prefill.\n"
               << "All emitted model tokens including reasoning. Check visible_tok_s and answers.txt separately.\n";
        double best = 0, matched = 0;
        string name;
        double complete = 0;
        string qualified;
        for (const auto & plan : plans) {
            auto & r = summary.at(plan.name());
            auto & edit = edits.at(plan.name());
            check(r.count && r.emitted > 0 && r.ms > 0, "empty generation workload");
            report << plan.name() << "  " << r.rate() << " tok/s pooled, " << percentile(r.speeds,.5)
                   << " median, " << 1000*r.visible/r.ms << " final-channel tok/s. At 20+: " << r.over20
                   << "/" << r.count << " prompts, completed " << r.finished << "/" << r.count << ", finished with final text " << r.answered << "/" << r.count << ". " << edit.rate() << " on edits. Exact edit present " << edit.edits_passed << "/" << edit.count << ". Drafts " << r.accepted << '/' << r.proposed
                   << " accepted, " << double(r.emitted)/r.calls << " emitted/call. Matched own plain " << r.same
                   << '/' << r.count << ", upstream " << r.upstream_same << '/' << r.count << ".\n";
            best = max(best,r.rate());
            if (r.upstream_same == r.count && r.same == r.count && r.answered == r.count && r.rate() > complete) {
                complete = r.rate();
                qualified = plan.name();
            }
            if (r.upstream_same == r.count && r.same == r.count && r.rate() > matched) {
                matched = r.rate();
                name = plan.name();
            }
        }
        check(matched>0, "no usable upstream reference");
        if (e.smoke) {
            report << "Smoke checks completed. Screening disabled for synthetic models.\n";
            return;
        }
        double baseline = summary.at(plans.front().name()).rate();
        report << "Fastest matched gain vs tuned plain upstream: " << 100*(matched/baseline-1)
               << "%. Remaining speed multiplier for 20: " << 20/matched << "x.\n";
        report << "\n20 tok/s screen: ";
        if (complete <= 0) {
            report << "INCONCLUSIVE. No matched plan finished all tasks with a visible final answer. "
                   << "Inspect stop flags and answers.txt before drawing conclusions.\n";
        } else {
            report << (complete >= 20 ? "REACHED on this short suite. Confirm sustained speed and task quality." :
                                         "BELOW TARGET for completed, identical greedy outputs on this suite.")
                   << "\nFastest complete matched plan " << qualified << ": " << complete << " tok/s.\n";
        }
        const Plan * finished = nullptr;
        for (const auto & plan : plans) {
            const auto & r = summary.at(plan.name());
            if (r.answered == r.count && (!finished || r.rate() > summary.at(finished->name()).rate())) finished = &plan;
        }
        if (finished) {
            const auto & r = summary.at(finished->name());
            report << "Fastest plan that finished every task with an answer, same words or not: " << finished->name() << " "
                   << r.rate() << " tok/s, " << r.upstream_same << '/' << r.count << " identical to upstream.\n";
        }
        report << "Fastest matched decode including capped answers " << name << ": " << matched
               << " tok/s. Fastest regardless of parity: " << best << " tok/s.\n"
               << "Single CPU request. Qwen4 untested. No learned draft model. No sustained speed or task correctness certification.\n";
        report.flush();
    }
};
