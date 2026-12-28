ATE Phase 1B | 20 tokens per second on one NUC request
=====================================================

1. Extract ALL files to a writable local folder on the Windows NUC.
2. Plug in power, close Ollama and other heavy programs. Keep Windows awake.
3. Double-click RUN-NUC.bat. Allow about 1 to 1.5 hours.
   Hashing and initial 4K prefill can each look idle for several minutes.
4. Send back the new NUC-...-RESULTS.zip beside the launcher. SUMMARY.txt is
   also readable in the timestamp-independent NUC-... directory.

Requires Windows 10/11 x64 with AVX2, FMA, F16C, BMI2, Windows PowerShell 5.1,
and the existing GPT-OSS 20B Ollama blob. The reference machine has 32 GB.
The launcher validates the program checksum and looks in OLLAMA_MODELS and
the usual user profile location. If needed, select the local GGUF or Ollama
blob in the file picker. The model SHA-256 must match the pinned GPT-OSS 20B
weights. Everything runs offline. No installation or model download is needed.
The ZIP contains the launcher, executable, this guide, two licenses and SHA256.txt.
Extract all six files together. The launcher checks the completed report, the
CSV row counts and the eleven archived result files before displaying Done.
A failure leaves a partial report directory. Send the last screen or runtime.log.
The runtime log can contain a local model path. Prompts are bundled examples.

How to read SUMMARY.txt
-----------------------

* Start at the bottom. Look for COMPLETE, the fastest plain and lookup rates,
  and the fastest result matching every upstream greedy output. Check edits
  separately. A 20 tok/s result on edits alone applies only to those edits.
* The 20 tok/s screen requires all ten tasks to stop naturally with final
  content and match both plain controls. INCONCLUSIVE means no plan qualified.
  The separate rate including capped outputs is diagnostic only. Review the
  task answers before treating a throughput gain as useful.
* One more line names the fastest plan that finished all ten tasks with an
  answer, even if its words differ from upstream. It is not a pass. Long replies
  give small rounding differences more chances to change a word, so compare the
  answers in answers.txt before trusting that plan.
* This short version scores one word at a time and does not guess ahead. To
  measure guessing too, set kWidths to {1,2,4,8} in tools/phase1b/replay.hpp,
  restore the row counts in the launcher and the checker, and rebuild. The
  text below about widths, drafts and lookup applies only to that version.
* Decode throughput uses total emitted tokens divided by total elapsed decode
  seconds. It includes lookup, target evaluation, sampling, rejected work,
  bookkeeping and KV rollback. Tokens already in the prompt, the first token
  from prefill, discarded guesses and stop tokens contribute zero. Width is
  the anchor plus proposed tokens. A hit can yield several confirmed tokens.
* GPT-OSS may reason before its answer. The final-channel column counts only
  visible final content during the same interval. Check completion counts,
  answers.txt, token mismatches and the exact edit checks before trusting a
  speedup. Equal outputs can still contain mistakes. A short screen needs a
  longer follow-up on fresh tasks. Qwen4 requires a separate measurement.

What runs
---------

One pinned llama.cpp build, one CPU request, greedy decoding, full vocabulary.
The English filter is disabled. U, A, P and F score every word exactly. S is P plus
the word-table shortcut on single positions: a 4-bit first look, the best 4,000
words scored exactly, the rest roughly. All modes share the
same loaded weights, full sliding-window storage and upstream prompt prefix.
Packed copies stay allocated after warm-up. Compare warm paths, not peak RAM
in separate processes. U means the pinned upstream CPU kernels in this build.
A enables grouped attention. P adds lossless BF16 weight packing for single
positions and ATE's BF16 kernel for batches. F uses the same packed single
path and upstream batch math. The suffix 4 or 8 is the worker count.

Replay starts at the same 4096-token prefix every time. Each call scores one
word. Each configuration has three warmups, two reverse-order passes
over 30 excerpts, and five separate profiling calls. Timers exclude prefill,
cache setup, logit comparisons, profile barriers and file writes. The replay
is a fixed workload. Its sample selection does not estimate acceptance.

Generation uses three setups (upstream, fastest exact ATE, fastest shortcut)
and ten fixed tasks: four Python edits, three new-code tasks,
one reasoning problem and two chats. The same 4095-token state is reused for
every mode of each task. The last input token provides cached time to first
token. The shared
background prefix is at most 3072 tokens. It shrinks in multiples of 512
when the longest task needs more space. Every task still starts with 4096
input tokens, and the request is preserved in full. Decode caps include
the first token (1,024 for every task). Matrix means choose the setups before generation. There is always
one plain run for upstream, one for the fastest exact ATE setup and one for the
fastest shortcut setup. Prompt order is
fixed and mode order reverses every other task.

Files in the result
-------------------

SUMMARY.txt      Speed, 20 tok/s budget, exact output parity and acceptance.
host.txt         CPU/OS, digest of model and executable, start/end UTC.
settings.txt     Revision, patch fingerprint, compiler and runtime settings.
inputs.txt       Base prompt and continuation token IDs for fixed replay.
widths.csv       10 configurations, round means, median, p95 and budget.
replay.csv       600 timed verifier calls, path hits and score checks.
profile.csv      50 separate calls with operator timings and expert overlap.
generation.csv   One row per task and mode. Decode times in ms.
cycles.csv       Each verifier call including misses, rejected work and rollback.
answers.txt      Raw greedy answers with IDs. No generated code is executed.
runtime.log      Local runtime diagnostics.

The reference for paired logits is upstream at eight threads on the same
width. Serial comparisons use upstream one-position decoding. Approximate
scoring is off. Floating-point reductions can still move greedy choices.
The full-token output comparison also checks for a stop versus a token cap.
The edit check looks for the exact expected Python module in the final answer
(1 present, 0 absent, -1 other tasks). It is strict about formatting. A task
that reaches its cap may have no complete answer. Check remaining tasks manually.

Expert counts sum the distinct experts per routed matrix. Dividing by expert
operations gives the average per matrix. Logical bytes count each named
shared weight or distinct expert slice once per call, using stored tensor
sizes. Actual packing, cache reuse and DRAM transfers can differ. Profile
times include diagnostic synchronization. Process read bytes include cached
I/O. Faults include soft faults. A missing process metric is -1. Effective
clocks, temperature, exact SSD traffic and hardware DRAM counters are unavailable.

Developer build and verification
--------------------------------

From the project root with the pinned third_party/llama.cpp checkout, CMake,
MinGW-w64, Git, Python 3 and shasum, run sh scripts/build_phase1b.sh.
The benchmark overlay is applied to a separate staged runtime. The ordinary
chat build retains its own switches. The launcher and project plan must pin
the same model hash. A tiny random-model test uses TARGET=mac on Apple silicon,
Rosetta and tests/llama/tiny_model.py. Its results have no predictive value
for NUC speed.
Check the local result with python3 tools/phase1b/check_smoke.py DIR 4096
after a --smoke4k run. This exercises all ten task templates and uses a
shortened sweep on synthetic weights. A real result must say COMPLETE and
must not contain a synthetic-model warning.

## NUC result, short version (user-run 2026-12-27, `dist/NUC-881-17791-RESULTS.zip`)

Complete in 55 minutes. gpt-oss:20b, 4096-token context, greedy, up to 1024 tokens, 10 tasks.

| Setup | tok/s pooled | median | same words as U8 |
|---|---|---|---|
| U8 (unmodified math) | 4.68 | 4.70 | 10/10 |
| P4 (attention + packing) | 7.03 | 7.11 | 4/10 |
| S4 (P4 + word-table shortcut) | 7.94 | 8.21 | 4/10 |

- S4 and P4 gave identical token ids on 10/10 tasks (4,989 words).
- Where they differ from U8 (6 tasks) the answers read as the same quality. The merge-intervals tests
  pass and the LRU cache example runs, for both U8 and P4 (run on the Mac).
- Code edits: 3 of 4 exact. The fourth fixed the bug but also rewrote comments; U8 did the same.
- 9/10 finished; the LRU task hit the 1024-token cap in every setup, so the summary says INCONCLUSIVE.
- Prompt reading is slow: 4095 tokens took 172 s (about 24 tok/s, U8).
- 20 tok/s not reached: 2.5x more would be needed from S4.
