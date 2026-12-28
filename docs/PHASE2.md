# Phase 2: tensor engine

## 1. Long-context attention (one new token)

### Problem
gpt-oss-20b on the NUC (llama-bench, CPU only) drops from 5.77 to 3.72 tok/s (4 threads)
and from 5.58 to 4.08 tok/s (8 threads) when 4K of context is filled: 66 to 96 ms more per
token (`reports 3/`).

### Likely cause
ggml's CPU decode path (`ggml_compute_forward_flash_attn_ext_f16_one_chunk`) walks the whole
cache once per query head, one row per call, with a scalar `expf` per row. gpt-oss has 64
query heads sharing 8 key/value heads. The code is the same in ggml 1b7fc2e, llama.cpp
4aec11771 and llama.cpp master (checked 2026-12-23).

### Change
`backends/cpu/attn_decode.cpp`: eight query heads that share keys and values are handled
together, over blocks of 64 rows, with a vector `exp`. Work is handed to threads in small
parts. Q stays in F32. Needs AVX2, FMA and F16C.

### Results
`ate-attn` runs ggml's operation and the new kernel on the same random data with
gpt-oss shapes, 12 full-context layers, cache read from memory each time.

Largest error against double precision over 191 cases (key sizes 32 to 128, several head
groupings, sharply peaked attention, irregular masks): ggml 5.1e-6, ATE 6.0e-6. A review found
that one long F32 score sum was 5 to 7 times less precise than ggml when attention was peaked;
scores are now summed in runs of 32 terms.

On an Apple M1 running the x86 build under Rosetta 2 (**not the target machine**):

| threads | rows | ggml ms | ATE ms |
| --- | --- | --- | --- |
| 4 | 4352 | 66.0 | 17.3 |
| 8 | 4352 | 84.0 | 20.2 |

On the NUC (i5-8259U, `reports 3/nuc-attn.md`):

| threads | rows | ggml ms | ATE ms |
| --- | --- | --- | --- |
| 4 | 256 | 1.5 | 0.7 |
| 4 | 4352 | 69.2 | 7.1 |
| 8 | 256 | 1.0 | 1.0 |
| 8 | 4352 | 40.7 | 7.0 |

A filled 4K context adds 67.7 ms (4 threads) and 39.6 ms (8 threads) with ggml, against 6.4 and
6.0 ms with ATE. llama-bench showed 96 and 66 ms added, so this kernel accounts for about 60 to
70% of the slowdown; the rest is not explained.

### Inside llama.cpp
`patches/llama.cpp-4aec11771-attn-decode.patch` adds the kernel to llama.cpp 4aec11771
(source in `third_party/llama.cpp`, not committed). `ATE_ATTN=0` switches back to the original code.

Checked on a tiny random-weight model with gpt-oss's attention shapes (x86 under Rosetta, 1, 4
and 8 threads): same top token in 120 of 120 steps. On identical inputs the two kernels differ by
at most 1.4e-5 (measured before the precision fix); final scores differ by up to 2.3e-3, close
to the original code's own change between thread counts (1.0e-3). The same top token in 204 of
204 steps, including two conversations and a deleted tail.

**Several conversations in one shared cache use the original code** (llama.cpp passes a row list
there). llama-server's default is such a setup, so it needs `-np 1` to use this kernel.

### Measured on the NUC (gpt-oss-20b, `reports 3/nuc-attn-llama-bench.md`)

| threads | context depth | standard tok/s | new tok/s |
| --- | --- | --- | --- |
| 4 | 0 | 6.23 ± 0.12 | 6.06 ± 0.35 |
| 4 | 4096 | 4.47 ± 0.05 | 5.91 ± 0.04 |
| 8 | 0 | 6.43 ± 0.04 | 6.48 ± 0.23 |
| 8 | 4096 | 4.76 ± 0.12 | 6.26 ± 0.07 |

At 4K depth, best thread count: 4.76 to 6.26 tok/s (+32%). The slowdown from filling the context
falls from 26% to 3%, so the earlier "60 to 70% explained" understated this kernel's share.
Empty-context speed is unchanged within noise.

### Several tokens at once (for checking guesses)
2 to 32 tokens in one batch, each with its own mask, split by key/value head and groups of four
tokens (needs at least 4 key/value heads). `ate-attn`: 331 cases, largest error 6.2e-6 (ggml
5.1e-6; limit is now 1e-5, twice ggml's own worst, because 5e-6 was stricter than ggml). On the M1
under Rosetta, 12 layers at 4352 rows, 4 threads: 8 tokens 516 ms with ggml, 145 ms with ATE;
3.6 to 3.8 times faster from 2 to 32 tokens (8 threads: 2.1 to 3.9). Not timed on the NUC.
In llama.cpp, on the tiny model: all 132 several-token attention calls took the new code, same
top token in 425 of 425 steps, largest score difference 4.1e-3.

### Re-check of the several-token step (2026-12-23)
- Clean copy (`scripts/fetch_llama.sh`) matches the working copy; `tests/llama/run.sh` passes at 1, 4
  and 8 threads (425 of 425 same top token, largest score difference 3.2e-3) and fails with a
  planted mask bug (186 of 425). `scripts/build_llama_win.sh` builds both Windows packages from it.
  The patched llama.cpp also builds on ARM.
- Found: with 2 of 8 experts used, one result of 425 differed by 0.33. All 1,110 attention calls
  agreed with the original code to 2.1e-5; 1 of 52,982 expert choices differed, where the 2nd and 3rd
  experts were 6.8e-5 apart. The test model now uses all experts, so rounding cannot flip a choice.
  A real model picks a few experts too, so such flips can happen between any two kernels or thread counts.
- Weaker speed-up with 8 threads and few tokens (M1, Rosetta): 2.1x at 2 tokens, 2.5x at 4; 4 threads
  3.5x to 3.8x. With 4 key/value heads and 8 threads, as low as 1.1x. No measured case was slower.
- Added an assert that the scratch memory sized in `ggml-cpu.c` is large enough.

### Guessing ahead (step 2)
`start-chat-guess.bat` adds llama.cpp's `ngram-mod` guesser (no download): `n-match 24`, `n-min 4`,
`n-max 16`. The default drafts 48 to 64 words, more than the 32 the fast attention takes.

- `tests/llama/run.sh` now guesses ahead and removes wrong guesses over 1,800 positions (past the
  sliding window's cells): 237 steps, 871 wrong guesses removed, largest difference from one-token
  decoding 0.013 (the original attention: 0.014 to 0.016). Passes at 1, 4 and 8 threads.
- llama-server on a tiny random model, temperature 0: output identical with guessing off, with the
  setting above, and with a deliberately poor guesser (3,335 guesses on one request, 48 right).
  With one forced word, 534 of 534 guesses were accepted.
- Random sampling: the n-gram drafters use sample-and-match, so the same seed gives the same words
  with guessing on or off. 1,500 seeds, chat defaults and temperature 1: identical answer counts
  (18,862 guesses, 7,023 accepted); a colder control differs (p = 3e-20).
- Chat page with the start file's flags: sends and streams with guessing on; a finished
  `/v1/chat/completions` reply accepted 350 of 350. A stopped reply prints no statistics. The page
  has no temperature setting.
- **Estimate, not a measurement:** simulating the guesser on an edited 240-line file, with each extra
  checked word costing 0.3 to 0.45 of a normal one (from the NUC chat log's prompt speeds), gives
  1.7x to 2.8x for editing code and 1.0x for new writing. It assumes the model copies unchanged
  lines exactly and covers only the file being written, not the model's thinking, which is not
  sped up, so a whole reply gains less. Real gain: step 3 on the NUC.

### First NUC run with guessing on (user-run log)
No code was pasted (new prompt text: 72 and 47 tokens), and no `draft acceptance` line appeared, so
no guesses were made. 1,303 tokens at 5.80 tok/s (earlier chat runs without this: 5.79 and 5.81).
The new Windows files run. Several-token attention has not yet been exercised by real guesses on the
NUC. Test input for the next run: `tests/nuc/guess_test_code.txt`.

### Chat server
`dist/ate-chat.zip`: patched llama-server with llama.cpp's chat page (ggml-org/llama-ui b13660,
2,773,520 bytes, sha256 e3466a62...d7badb, checked), llama.cpp's gpt-oss chat template (Ollama's
file carries none) and a start script (`-np 1`, 8K context, 8 threads, this PC only, `--cors-origins localhost` so other web
pages get 403; the default allowed any page to use the model). The x86
build was run here with a tiny random model carrying gpt-oss's tokenizer: page served, template
applied, new code active, the same 40 reply tokens as the original code in two turns.

Run on the NUC by the user: loaded, new code active, 5.79 tok/s (53 tokens) and 5.81 tok/s
(921 tokens), context about 1,000 tokens. Ollama's earlier short-prompt run was 5.19 tok/s.

### Not done yet
- Answer quality against Ollama on real prompts.
- Output quality has not been compared on real prompts.
- Shapes other than key size 32 to 128 in steps of 32 with an even number of query heads per
  key head keep using ggml.

## Tensor engine and timing tool

**Timing tool.** `ATE_TIMING=1` times every step of a single-token graph and prints, per part (final
word table, attention weights, experts, looking back over the chat, everything else): ms per word,
share, GB read and GB/s. It prints at exit and every 100 words. GB values are computed from tensor
sizes (experts: only the chosen ones), not measured by the hardware.

**Tensor engine** (`backends/cpu/gemv_bf16.cpp`, AVX2/FMA). BF16 weights times 1 to 32 F32 vectors:
the attention weights and the final word table, about two thirds of the bytes read per word of
gpt-oss:20b. The experts (MXFP4) are not covered. Prompt batches over 32 tokens keep the original
code. **Off unless `ATE_GEMV=1`**, until a NUC timing shows that it is faster. No speed claim yet.

The vector stays F32 (ggml rounds it to BF16 first), so results change slightly: they move towards
exact arithmetic. No precision is reduced.

Checks:

- `ate-gemv` (ctest `gemv_bf16`): 130 shapes against double precision, largest error 1.4e-7 of the
  summed magnitude. Skipped on CPUs without AVX2/FMA.
- `tests/llama/run.sh`, BF16 part, 1, 4 and 8 threads: where every step uses the new code, scores are
  within 0.006 of exact arithmetic on the same weight values; the original code is up to 0.33 away
  (the tiny random model is very sensitive to rounding).
- Guessing ahead with BF16 weights: a batch agrees with one token at a time within 0.0072 with the new
  code; the original code differs by 0.16.
- Planted bug (last 16 values of each row dropped): the test fails.
- The first version of this test compared all scenarios with one limit and failed: long prompts use
  the original code in both runs, so their history is rounded either way. Only the all-new-code steps
  are now held to the limit; the others are printed.

**NUC run:** `run-ate-timing.bat` in `ate-bench.zip` prints the timing table with the standard math and
with the tensor engine.

### NUC timing result (user-run, gpt-oss:20b, 8 threads, llama-bench tg48, 145 words)

| part | GB read per word | standard ms | tensor engine ms |
| --- | --- | --- | --- |
| final word table | 1.158 | 43.0 | 43.0 |
| attention weights | 1.274 | 49.1 | 49.4 |
| experts | 1.269 | 50.7 | 52.9 |
| looking back over the chat | 0.013 | 1.3 | 1.2 |
| everything else | 0.009 | 4.6 | 4.1 |
| total | 3.723 | 148.7 | 150.7 |

Tokens per second: standard 6.82 ± 0.12, tensor engine 6.73 ± 0.09.

**No gain.** The large parts run at 24 to 27 GB/s with either kernel, which is the machine's measured
read bandwidth (24.7 GB/s). Decoding one word is limited by memory, not by math. By the plan's
validation gate the kernel is not retained as a speed-up: it stays off (`ATE_GEMV`). The experts
difference is in code the kernel does not touch.

Open: the chat server measured 5.8 tok/s against 6.8 here; the difference is not explained yet.

## Lossless packing check (`ate-pack`)

Decoding one word is memory-bound, so the next lever is fewer bytes. `backends/cpu/bf16_pack.cpp`
stores a block of 32 BF16 values in 49 bytes (12.25 bits a value): a base byte, 4 bits a value (sign
and distance below the base) and each value's low byte unchanged. Values too far below the base go to
an exception list. Every value comes back bit for bit. It is unpacked while the matrix-vector product
reads it.

Checks (Mac): `ate-pack --check` (ctest `bf16_pack`), 198 shapes including infinities, NaNs and signed
zeros, packs and unpacks without a changed value; kernel within 3.4e-7 of double precision. Planted
bugs (exceptions dropped, two values swapped, limit off by one) each fail it.

On a random test model the size is 78% of BF16. Under Rosetta the packed kernel is about twice as
slow as the plain one; Rosetta imitates AVX2, so this says nothing about the NUC.

**Not known yet:** the size on the real gpt-oss weights, and whether unpacking keeps up with memory on
the NUC. `run-ate-pack.bat` in `ate-pack.zip` measures both (build: `scripts/build_pack_win.sh`).
Nothing is wired into llama.cpp; that depends on the result.

### Packing on the NUC, and in the engine

User-run `run-ate-pack.bat` on gpt-oss:20b, 8 threads: size 77% of BF16, 0 of 1.2 billion values
changed, exceptions 0.03%. Math time per word, stored / packed: final word table 41.0 / 31.6 ms,
attention weights 44.9 / 34.6 ms, together 85.9 / 66.2 ms (saves 19.7 ms). Gain confirmed, kept.

In llama.cpp, `ATE_PACK=1`: the first single-word step packs each BF16 weight table into a copy in
memory (about 2 GB more; the model file is not changed). One word at a time reads the packed copy;
2 to 32 words at once use the unpacked ATE kernel, so both do the same arithmetic; longer batches
keep the original code. The timing table counts packed bytes and leaves the one-off packing time out.

`tests/llama/run.sh` with packing, 1, 4, 8 threads: within 0.0053 of exact arithmetic where every
step uses ATE's math (original code: 0.34); guessing agrees with plain decoding within 0.012.

`start-chat.bat` has packing on. **Not yet measured:** tokens per second on the NUC with packing in
the engine; `run-ate-timing.bat` compares standard and packed.

### First NUC runs with packing in the engine

- llama-bench: standard 6.81, packed 5.92 ± 2.01 tok/s. Final word table 43 → 33 ms as expected, but
  experts, attention look-back and small ops slowed too, fading over the run. Inconclusive.
- Chat (1216 tokens): 6.07 tok/s against 5.81 before. Typical 3-second stretch 6.43 against 5.8, but
  stalls down to 2.1; two earlier chats never went below 5.25. **Cause not known.**

Changes after these runs: only thread 0 looks up the packed copy (no lock that all threads take);
8 instead of 256 sample values are re-read from the original weights at each step; the timing tool
prints every 100 words by itself, with free memory, program memory and page faults (Windows);
`run-ate-timing.bat` alternates standard and packed, twice each. Retested at 1, 4, 8 threads (the
last two changes at 4 threads). `start-chat.bat` has packing off until a run shows a gain without stalls.

### Alternating NUC run: packing kept

| turn | standard tok/s | packed tok/s |
| --- | --- | --- |
| 1 | 6.86 ± 0.22 | 7.97 ± 0.08 |
| 2 | 6.75 ± 0.11 | 7.24 ± 0.52 |

Steady stretches: 145 to 153 ms per word standard, 125 to 136 ms packed. Packed beat standard in both
turns, so it is on in `start-chat.bat`.

**Open: slow spells.** Turn 2 packed started with a 100-word stretch at 203 ms: the final word table
was normal (32 ms) while steps made of many small pieces slowed (look-back 1.2 → 18.5 ms, small ops
4 → 29 ms). Free memory (3.0 GB, against 2.8 in the clean turn) and page faults (the same count) do
not explain it, so memory paging is ruled out as far as these counters see. It looks like something
else taking processor time; not confirmed. Seen in 2 of 3 packed bench runs and in the chat, in none
of 3 standard bench runs. The table printed at exit shows memory after the model is unloaded.

### NUC run with a long chat (4096 tokens), `run-ate-4k.bat`

| turn | standard tok/s | packed tok/s |
| --- | --- | --- |
| 1 | 6.40 ± 0.03 | 6.98 ± 0.08 |
| 2 | 6.02 ± 0.12 | 6.96 ± 0.08 |

Mean 6.21 -> 6.97, +12%. Steady stretches, ms per word, standard -> packed: final word table
42.5 -> 34.2, attention weights 49.8 -> 39.0, experts 52.7 -> 55.4, total 158.9 -> 143.0. Attention
was on in all four runs. No bad stall; the first stretch of packed turn 2 was slower in the small
parts (162.8 ms). Packed runs use 1.8 GB more memory (2.7-3.6 GB free while running). This replaces
the earlier 7.3 estimate and lowers what the word-table first look could reach: about 7.6 to 8.3
tok/s (calculated, not built), about 9 with 8% better memory reading.


## English and code only (`ATE_ENGLISH=1`, added 2026-12-24)

Off unless chosen. When the model loads, words written in non-Latin scripts are marked from its own word
list, and the output word table is not multiplied for them (they get a score of -1e10). The model file is
not changed. Latin letters (with accents), digits, symbols, emoji, a single Greek letter and control tokens
are kept. Rule: `backends/cpu/row_filter.hpp`.

- gpt-oss word list (rule run over `tokenizer.json`): 57,390 of 201,088 rows left out (28.5%).
- Works only with a BF16 output table stored as `output.weight`; otherwise it says it has no effect.
- While on, the model cannot write other scripts (including Greek words). It still reads them.
- Mac test, tiny model with a mixed-script word list: 131 of 512 rows left out; other scores within
  0.008 of the same run without the switch, at 1, 4 and 8 threads, with and without packing.
- NUC, 4K (`run-ate-english.bat`, user-run 2026-12-24): all words 7.16 / 6.62, English only 7.14 / 7.17 tok/s
  (mean 6.89 -> 7.16). Word table 33 -> 24 ms per word (0.889 -> 0.636 GB). The overall gain (about 4%) is
  smaller than the run-to-run swing, and below the calculated 7.5.

Windows: `run-ate-english.bat` (speed, all words against English only), `start-chat-english.bat` (chat).

## Why is the look-back step slow? (test built 2026-12-24, NUC run pending)

In the 4K run it takes about 9.5 ms per word for about 0.11 GB (about 12 GB/s; the other parts read at
22-26 GB/s). Lead, not proven: the kernel reads, for one key/value head at a time, 128 bytes from every
1 KB row. `ate-attn --lookback` (`dist/ate-lookback.zip`, `run-lookback.bat`) times read-ahead variants,
smaller parts and a plain read of the same data. All variants give the same results (Mac, Rosetta).

## Reading a prompt: experts several words at a time (`ATE_MOE_BATCH=1`, added 2026-12-27)

The Phase 1B NUC run read 4095 tokens in 172 s. The experts are kept in ggml's repacked layout
(`CPU_REPACK`, 9.7 GB in that run's log), which has an AVX2 routine for several input rows
(`gemm`) and one for a single row (`gemv`). For experts (`MUL_MAT_ID`) ggml calls the single-row one
once per word, even when a batch sends an expert dozens of words. With the switch on, an expert with
four or more rows takes them through the existing `gemm` (`repack.cpp`); 1 to 3 rows stay as before.

Off unless `ATE_MOE_BATCH=1`, until the NUC shows a gain. **No speed claim yet.**

Checks (Mac, Rosetta, tiny model with MXFP4 experts): scores identical to the switch off at 1, 4 and
8 threads (in `tests/llama/run.sh`). A planted output error fails it. (A first planted error, swapping
two rows, cancelled itself over the three expert matrices and changed nothing.)

NUC: `dist/ate-prompt.zip`, `run-prompt-check.bat`. Reads a 2048-token prompt with the switch off and
on, twice each, and compares the scores at every 16th token. Writes `result-prompt.txt`.

## Threads and read-ahead check (`run-speed-check.bat`, added 2026-12-28; NUC run pending)

The NUC's memory test read 29.5 GB/s with read-ahead against 24.1 without (8 threads, plain read). The
three heavy reading loops now ask for data early when `ATE_AHEAD=<bytes>` is set: packed weights
(`bf16_pack.cpp`), the experts' one-word loop (`arch/x86/repack.cpp`) and the word table's first look
(`ate_hooks.cpp`). Off by default, also in the chat. It only asks for data early, so scores do not change.

`tools/speed_check.cpp` (`dist/ate-speed.zip`) times one word at a time with 4, 6, 7 and 8 threads, each
with read-ahead 0, 1024 and 4096 bytes, three turns of 40 words, and writes `result-speed.txt`. It
reports the largest score difference against the same thread count without read-ahead.

Mac (tiny random model, Rosetta): the tool ran with 0 score difference; the timings mean nothing for
the NUC. The Windows program has not been run.

## 8-bit and 4-bit attention weights: comparison (`run-compare.bat`, added 2026-12-28; NUC run pending)

`ATE_ATTN_BITS=8` or `4` makes a Q8_0 / Q4_0 copy of the attention weights in memory when the first word
is decoded. The model file is not changed. It **changes answers**; off unless set, also in the chat.
Q4_K cannot be used here: it needs a row width divisible by 256, and most of these tables are 2,880 wide.

- `tests/llama/small_check.cpp`: on gpt-oss's table shapes, 1, 5 and 64 vectors, 1, 4 and 8 threads, the
  numbers are identical to llama.cpp's for the same weights stored as Q8_0 / Q4_0.
- All 24 attention tables of the 6-layer test model take the shrunk path.
- A whole-model run against a test model file with 4-bit attention did **not** match closely (same top
  token 338 of 425, largest score difference 0.82; against 16-bit 15 of 425). Cause not established; the
  test model is random and llama.cpp lays out a 4-bit model file differently in memory.

`tools/quality_check.cpp` (`dist/ate-compare.zip`) answers the ten Phase 1B tasks with 16-bit (as now),
8-bit and 4-bit attention: words a second, exact code edits, and at every word of the 16-bit answer
whether each setup would write the same word. Writes `result-compare.txt` and `answers-compare.txt`.
On the Mac it ran to the end on the tiny model. The Windows program has not been run.

## Model report (`run-report.bat`, added 2026-12-28; NUC run pending)

The requirement is one engine for any model. `tools/model_report.cpp` (`dist/ate-report.zip`) reads only a
GGUF header and says which speed-ups apply to that model and why not the others, by table layout and
format, never by name. `run-report.bat` reports every model in Ollama's folder into `result-report.txt`.

`tests/llama/report_check.sh`: on five test layouts, the report's YES/no matched what the engine switched
on in all 25 cases (chat history, packing, word shortcut, prompt experts, 8-bit attention). Not covered:
a "no" for chat history, read-ahead, and any real model. The Windows program has not been run.

## Wider attention heads (2026-12-28; not yet run on the NUC)

Grouped attention now takes head sizes up to 512 (was 128). Gemma 4 uses 256 in its windowed layers and 512
in its full-history layers. Heads up to 128 wide (gpt-oss) use the same block sizes as before.

- `ate-attn --check`: 477 cases including sizes 160, 256, 512; ATE 6.2e-06 against ggml 5.1e-06, PASS.
- Gemma 4-shaped random models (llama.cpp's `test-llama-archs` generator, resized to 256/512; dense and MoE):
  same top token in 425/425 steps, largest score difference 3.2e-04, at 1, 4 and 8 threads.
- Timing on the Mac under Rosetta (`ate-attn --shapes`, attention only): 1.02x to 2.7x for Gemma 4 head
  shapes, against 3.2x to 4.6x for gpt-oss. Not a NUC or whole-model speed.
- Several-token steps still use ggml for layers with fewer than 4 shared histories (E2B, E4B).
- No real Gemma 4 model has been run.

## NUC results, 2026-12-28 (files in `reports 4/`)

- **Speed check** (1024-word prompt, one word at a time): now (8 threads, no read-ahead) 109.4 ms average,
  9.14 words/s. Fastest: 4 threads with read-ahead 1024, 103.9 ms, 9.63 words/s (7 threads with 1024 ties).
  Read-ahead changed no score. Not comparable with the 7.94 tok/s of Phase 1B (different history length).
- **Prompt check** (2048 words, 8 threads): experts one word at a time 22.5 words/s, several words at once
  31.1 (1.39x); same top word at 256/256 places, score difference 0.
- **Model report:** gpt-oss gets every speed-up. Qwen2.5 1.5B and both gemma3 files get grouped attention
  and thread count only (their tables are Q4_K/Q6_K/F16).
- The report counted gemma3's picture tensors as experts and as weights read for each word; fixed after
  this run, so the two gemma3 sizes in `reports 4/` are too high.

Chat package rebuilt with these settings (`start-chat.bat`: read-ahead 1024, experts several at once,
4 threads writing and 8 reading; a .gguf file can be dragged onto it). The previous package is
`dist/ate-chat-before.zip`. **The rebuilt one has not been run on Windows.**

## First chat run of the rebuilt package (NUC, 2026-12-28)

Loaded and ran; all switched-on speed-ups reported active, 4 threads. gpt-oss: 8.24 tok/s over 2210 tokens
(about 8.7 early, 7.9 near 2,300 tokens of history), 8.43 over a later 219. Earlier chat log with packing
on: 6.07 (different prompts, so indicative only). The "no effect on this model" line at load came from
llama.cpp's memory-sizing dry run; silenced in the source, not yet rebuilt for Windows.

## Integrated GPU check (NUC, 2026-12-28): not used

`run-gpu-check.bat` with standard llama.cpp b13759 (Vulkan), gpt-oss, 2048-token prompt, 32 words, 8 threads,
tok/s. Processor only: 26.02 reading, 6.15 writing. GPU helping with reading (`-ngl 0`): 14.31 and 6.28.
All on the GPU (`-ngl 99`): 14.50 and 4.75. Reading was 1.8 times slower with the GPU, so no GPU work is
planned. Untested: picture reading for gemma3, and any GPU code of our own.

## 8-bit and 4-bit comparison, NUC results (2026-12-29, files in `reports 5/`)

gpt-oss, 10 tasks, answers up to 1200 words, 8 threads, no read-ahead (not the chat's 4 threads + read-ahead).

| setup | words/s (all) | words/s (median task) | same next word as today | finished | exact edits |
|---|---|---|---|---|---|
| today | 7.73 | 8.0 | 99.6% | 6/10 | 3/4 |
| 8-bit | 8.77 (+13%) | 8.85 | 99.0% | 6/10 | 3/4 |
| 4-bit | 9.52 (+23%) | 9.95 | 94.3% | 7/10 | 3/4 |

- "Same final answer 3/10" is exact text equality, so a code fence or a reworded sentence counts as different.
  Read by eye: code edits identical in all setups; the one "not exact" (edit4) is an added comment, today too.
- Jug puzzle: 8-bit and 4-bit answers are correct; today's run did not reach an answer within 1200 words.
- Monthly SQL task: 4-bit did not reach an answer within 1200 words; today and 8-bit did.
- Not measured: 4-bit with the chat's settings, long chats, harder reasoning. Ten tasks is a small sample.
- 4-bit stayed at the low end of the earlier 10-14 estimate. It remains off.

Mac check of the 4-bit switch with the chat's other switches (random toy gpt-oss model, Rosetta): active at
1, 4 and 8 threads, no crash; the same run repeated gives identical scores. Changing the thread count moves
scores more with 4-bit (same top word 413-421 of 425) than llama.cpp without ATE (423 of 425); cause not found.
`scripts/windows/start-chat-4bit.bat` runs the normal chat with it; not yet run on Windows.

## Qwen and Gemma shaped models (2026-12-29, Mac only)

Checked on small random stand-ins built with the real files' mix of number formats (Qwen 3.6: Q4_K and Q6_K;
Gemma 4: Q4_K, Q5_1 and Q8_0, with the input table reused as the word table). No real weights, no speed measured.

- **Word-list shortcut** now also works on F16, Q8_0 and Q6_K word tables, including a reused input table. llama.cpp
  is told not to rearrange a table the shortcut reads. With the 4-bit first look, the top word matched the run
  scoring every word at all 425 steps on both stand-ins.
- **`ATE_SHORTCUT_BITS=1`** (1-bit first look, idea from llama.cpp pull request 34304): same top word, but rough
  scores were off by about half of their spread, above the test's limit. Off by default.
- **Grouped expert math** changed scores with Q4_K experts, so it now runs only for MXFP4 (gpt-oss). After this,
  on and off gave identical scores on both stand-ins.
- **Test set:** 3 of its 9 groups were run after these changes (attention, BF16 math and packing, read-ahead).
  Not run yet: grouped expert math, English only, word shortcut (both tests), the table recount, 8/4-bit attention.
