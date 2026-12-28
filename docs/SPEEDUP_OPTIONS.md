# Other speed-up options: memory, work per reply, SSD and parallel

gpt-oss 20B on the NUC8i5BEH. llama.cpp commit `4aec11771`.
Labels: **MEASURED** (on this NUC), **CODE** (read in the source, not run), **CALC** (arithmetic),
**ASSUMED** (not checked).

Where one reply stands: about 3.72 GB read per token at about 25 GB/s. With packing about 3.16 GB,
7.9 tok/s on a short chat (CALC, matches the 7.2-8.0 MEASURED).

## Recommended, in order

| # | Option | What it improves | Expected | Effort |
| --- | --- | --- | --- | --- |
| 1 | Reasoning "low" | fewer tokens per answer | answers arrive sooner, amount unmeasured | minutes |
| 2 | Rough first look at the word table | every token | 7.9 -> 8.8 to 9.8 (CALC) | check, then kernel |
| 3 | Better memory reading | every token | at most about 8% | small test first |
| 4 | Several chats or agents at once | total output | up to about 14 tok/s in total with 4 (CALC) | work on the attention engine |
| 5 | Save long documents' state to SSD | wait before the first word | unmeasured | small |

On one reply, 2 and 3 together reach **about 10 tok/s at best** (short chat). Neither reaches 20.

## Memory

**First look at the word table.** **CODE** llama.cpp multiplies the whole table (201,088 rows, BF16,
1.16 GB) for every token. Keep a small copy in RAM (8-bit: 0.58 GB, 4-bit: 0.29 GB), score all rows
with it, then score only the best few thousand with the original rows. The model file is not changed.
Risk: the rough pass misses a word the full pass would have chosen. It is not guaranteed exact, and
with sampling the rare words get approximate scores. Check before building: count misses on real
chats against the full calculation. Related research:
[CSV-Decode](https://arxiv.org/html/2511.21702v1) (other models and hardware).

**Better memory reading.** llama.cpp reads about 25 GB/s (**CALC** from 3.72 GB in 149 ms,
MEASURED); the best rate my profiler reached was 27 GB/s (**MEASURED**). That gap is the ceiling.
**CODE** llama.cpp uses no large pages on x86 and no software prefetch in `ggml-cpu.c`, `vec.cpp` or
`ops.cpp`. Large pages need the Windows "Lock pages in memory" right, which you would have to grant.
Test on made-up data first.

**Steadiness, not speed.** The packed copy sits next to the original weights (**MEASURED**: free
memory 2.8-3.0 GB packed, 4.6-4.7 GB standard). llama.cpp's `--no-mmap` and `--mlock` are untried.
Whether this causes the slow spells is not known.

**Not worth it:** packing the rest harder (the low bits of BF16 are close to random, **ASSUMED** from
the 77% result); skipping or blending layers (answers get worse).

## Less work per reply

**Reasoning "low".** **CODE** the chat template defaults to `medium`
(`openai-gpt-oss-120b.jinja:203`); llama.cpp has `--reasoning-effort` (`common/arg.cpp:3934`), which
reaches the template. Tokens are not faster; there are fewer of them. Weaker on hard problems.
Not run here.

**Save and reload a long chat.** llama.cpp has `--slot-save-path`. A long document is processed once,
saved to SSD and reloaded later instead of read again. Within a running server it is already reused.
gpt-oss may need an extra setting for this (**ASSUMED**); test it.

**The graphics chip.** **CODE** llama.cpp's Vulkan backend has MXFP4. **MEASURED** with my simple
OpenCL test (`reports 2/nuc-gpu.json`): the chip reads 24 GB/s (CPU about 25) and does 214 GFLOP/s
(CPU 452), and it shares the same memory. An earlier 5 GB/s read figure came from a faulty test.
Unlikely to help reply speed. Ranked low.

## SSD and parallel work

**SSD used as RAM: no.** **MEASURED**: your NVMe reads 1.7 GB/s against 25 GB/s for RAM (15 times
slower), and a small random read takes 72 microseconds against about 0.1. gpt-oss already fits in
RAM. Each extra GB per token taken from SSD would add about 0.6 s per token. Your second drive is a
5400 rpm hard disk, not an SSD (MQ01ABD100).

Where the SSD does help: Qwen4's 11.5 GB lookup table (a few small reads per token, which llama.cpp
handles), and saved chat state.

**Several requests at once.** llama.cpp has it (`-np`). Requests share one read of the weights:
**CALC** 4 requests emit 4 tokens per 277 ms, about 14 tok/s in total, about 3.6 each. No gain for a
single chat. My attention engine currently falls back to normal llama.cpp with a shared cache, so it
needs work first.

**CPU and graphics chip together:** same memory, so no.
**Two computers (llama.cpp RPC):** layers still run one after another. It helps only if the other
machine is faster, and then the NUC is not doing the work.

## Hardware: the route that would likely reach 20

A 16 GB graphics card in a Thunderbolt 3 enclosure. The whole gpt-oss file (13.8 GB) would sit on
the card, whose memory is roughly ten or more times faster. **ASSUMED**, not tested; it costs money,
is outside the plan's CPU / built-in graphics scope, and would not hold Qwen4 35B (about 23.7 GB).

## Fewer experts per token (added later; changes the answers, opt-in only)

Each of the 24 layers reads 4 of 32 experts per token. Unused experts are not read, so removing them
from memory would not make anything faster.

`--override-kv gpt-oss.expert_used_count=int:3 -lv 4` (tested on the Mac with a small random model:
8 -> 2 changed the output; the confirmation `n_expert_used = 2` shows only with `-lv 4`).

Long chat, packed, CALC from 55 ms of expert time out of 143 ms: 4 experts 7.0 tok/s (MEASURED),
3 about 7.7, 2 about 8.6. Speed and answer quality with real weights are not measured. The model was
trained with 4; a search reported accuracy losses on maths and code tasks when experts are cut.
With the word table first look and better memory reading on top: about 9 to 10 at best.

## Skipping word-table rows for English and code (counted 2026-12-24)

Counted from `openai/gpt-oss-20b` `tokenizer.json`, entries grouped by the writing system of their
letters: of 201,088 rows, 58,276 (29.0%) are words in non-Latin scripts or rows with no word at all.
67.1% are Latin-letter words; symbols, digits, emoji and unclear fragments are kept.

CALC from the long-chat run (word table 34 ms of 143 ms): 7.0 -> about 7.5 tok/s; with the word-table
first look as well, about 8.0 (8-bit) to 8.5 (4-bit). Not built or measured. Kept words get the same
scores; skipped scripts, Greek words included, could not be written while the switch is on.


## Word-table shortcut check (built and passed on the NUC 2026-12-24)

`tools/shortcut_check.cpp`, `dist/ate-check.zip`, `run-shortcut-check.bat`, result in `result-shortcut.txt`.
gpt-oss answers ten prompts (up to 150 words each). At every word it writes, all 201,088 entries are
scored in full and with an 8-bit and a 4-bit copy of the table; it counts words the chat could pick
that are missing from the best 1,000 / 4,000 / 16,000 by the rough score.

Bar, set before the run: with the 4-bit copy and 4,000 entries, under 1 different word per 1,000 at the
usual chat settings, and the copy scored clearly faster than the full table. Its copy timings use
ggml's general multiply, so they are an indication, not the speed of a tuned kernel.

Mac test (tiny random model): the table matches an independent recount (`tests/llama/check_shortcut.py`),
and the program's full scores match llama.cpp's within 0.005. Never run on Windows yet.

**NUC result (user-run; a browser video stream was open during the run, unknown whether closed before timing):** 1,471 words.
At the usual chat settings every shortlist size, 8-bit and 4-bit, gave 0.000 different words per 1,000, and
the most likely word was never missed. Without chat filters, 4-bit: 0.504 / 0.086 / 0.011 per 1,000 at
1,000 / 4,000 / 16,000. Scoring every word: full 33.5 ms, 8-bit 24.0 ms, 4-bit 14.4 ms. Self-check 0.028.
Passes the bar. CALC: word table about 33.5 -> 15.5 ms with 4-bit and 4,000 rescored, about 7.2 -> 8.0 tok/s.

## Word shortcut in the engine (`ATE_SHORTCUT=1`, built 2026-12-24)

Off in the engine unless `ATE_SHORTCUT=1`; on by default in `start-chat.bat` since 2026-12-24 (user's choice). For single
words: all rows scored from a 4-bit copy (Q4_0, made at the first word, about 0.33 GB), the best 4000
(`ATE_SHORTCUT_BEST`) scored in full; the others keep their rough score. Batches take the usual path.

NUC, 4K (`run-ate-shortcut.bat`, user-run 2026-12-24), tok/s turn 1 / turn 2 / mean:
as before 7.30 / 6.94 / 7.12; shortcut 8.27 / 8.19 / 8.23; shortcut and English only 8.49 / 8.25 / 8.37.
Word table per word (45-word stretches): about 33 ms -> 16 ms -> 12 ms. Whole word: 138-151 -> 120 -> 117 ms.
