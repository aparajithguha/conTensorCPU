# Review: cache-aware weight reuse for verification batches

llama.cpp commit `4aec11771`, unmodified upstream line numbers. GPT-OSS 20B, NUC8i5BEH.
Labels: **MEASURED** (on the NUC), **CODE** (read in the source), **CALC** (arithmetic),
**ASSUMED** (not checked; a test below settles it).

## Verdict

- **Stop** "weight reuse" as a feature of its own: upstream already reads each weight from memory
  about once per batch.
- **EAGLE-3 alone gives little or nothing here**: its drafter has weights to read too (section 4).
- **ATE's batch path may be slower than upstream's**: it does more conversion work per weight. This
  matters only if batches are limited by calculation. Not measured (section 1).
- A packed batch kernel is still possible. Build it only if test 1 shows batches are memory-bound.

## Changed after a second check

- The 2.29 figure **does** have a source: the RedHatAI model card, coding, 3 drafted tokens.
- Drafting cost was missing from the numbers. It removes most of the EAGLE-3 gain.
- The break-even table did not include the recommended setup (packed single tokens, upstream batches).
- "20 tok/s at width 8" contradicted the compute estimate. Removed.
- "ATE is probably slower" was stated too strongly. It depends on what limits the batch.

## Two corrections to the brief

- "Full-model packing was inconclusive" is out of date. **MEASURED**, alternating runs, empty context,
  8 threads: standard 6.86 / 6.75 tok/s, packed 7.97 / 7.24. Not yet measured at 4K.
- So at 4K the number to beat is probably about 7.3, not 6.26 (**CALC**: 160 ms less about 23 ms).

## 1. What upstream already does at widths 2, 4, 8

### BF16 projections and vocabulary head

- **CODE** One position: `llamafile_sgemm` declines (`llamafile/sgemm.cpp:4363`, `n < 2`), so ggml's
  dot-product loop runs.
- **CODE** Two or more: activations are converted to BF16 once, then the tinyBLAS AVX2 BF16 kernel
  runs (`ggml-cpu.c:1361`, call at `:1504`; `sgemm.cpp:4453`, class at `:565`, loop `gemm` at `:680`).
- **CODE** A job is 16 weight rows, taken 4 rows at a time against tiles of up to 6 vectors. The 4 rows
  (about 23 KB) are re-read for the next vector tile while still in cache.
- **CODE** The Windows build has these kernels (`LLAMAFILE`, `AVX2`, `CPU_REPACK` on; the BF16
  kernels are present in the compiled object).
- **Result:** DRAM reads once per batch at widths 2, 4 and 8. What repeats is compute: the weights are
  widened from BF16 once per vector tile (once up to 6 vectors, twice at 8).

### MXFP4 experts

- **CODE** Repacked at load on AVX2 (`repack.cpp:5110`, 8x8 layout), so `MUL_MAT_ID` runs in
  `repack.cpp:4782`: for each selected expert (`:4873`), for each token routed to it (`:4899`), one
  matrix-vector product over the thread's fixed slice of rows.
- Tokens sharing an expert are therefore grouped. A slice is about 0.55 MB per thread of a 4.4 MB
  matrix and is read again immediately, so it should come from cache (**ASSUMED**, no counters).
- **Remaining:** unpack and multiply per token. A matrix-matrix MXFP4 kernel exists
  (`arch/x86/repack.cpp:3642`) but this path does not use it.

### What ATE changes today

- With `ATE_PACK=1` or `ATE_GEMV=1`, batches of 2 to 32 use `gemv_bf16` instead of tinyBLAS. It works
  one vector at a time and widens every weight once **per vector**: 8 times at width 8, against 2.
- Both read each weight from memory once (mine in chunks of 20 rows). So memory-bound batches would
  run the same; compute-bound batches would be slower with mine. **Never measured.**
- It affects `start-chat-guess.bat` and prompt batches of 2-32, not one-at-a-time decoding.
- The KV cache (F16, about 100 MB per pass over the 12 full-context layers at 4K, **CALC**) is read
  per query token upstream; ATE's attention kernel reads it once per 4 tokens.

## 2. The "0.56 GB per batch, 23 ms" estimate

| Layer | Finding |
| --- | --- |
| Logical bytes | 2.432 -> 1.867 GB = 0.565 GB. **CALC** from the real weights. Correct. |
| DRAM traffic | Never measured. Inferred from time. |
| Cache reuse | Upstream already reads once per batch, so the saving is once per **cycle**, not per position. |
| Transfer time | 0.565 / 24.7 = 22.9 ms. Arithmetic correct. **MEASURED** kernel saving, one position: 19.7 ms. |
| Unpack cost | The packed kernel unpacks once per vector. A batch kernel must unpack once per block; not built. |
| Compute | Grows with width. Where it limits, the saving goes to zero. |

**Plausible wall-clock saving: 0 to about 20 ms per cycle.** At width 4 with 2.29 emitted tokens per
cycle and drafting included that is at most 8% (343 -> 320 ms, 6.7 -> 7.2 tok/s).

Compute, rough (**ASSUMED**): about 3.6 billion multiply-adds per position (1.2 BF16, 2.4 expert), so
30 to 50 ms per position at 40-60% of peak. Memory-bound up to about width 4, borderline at 8.

## 3. Smallest CPU-only test at a filled 4K context

### Test A: fixed token replay (tool not yet built; extends `tests/llama/e2e.cpp`)

1. Load once. Fill 4096 positions from a fixed token file.
2. Decode a fixed batch of n tokens (n = 1, 2, 4, 8) with output at every position, remove it from the
   KV cache, repeat. 3 warm-up cycles, then 30 timed ones. Take the batches from real continuation text
   and use several of them: which experts they pick drives the cost.
3. Configurations:

| Name | Attention | Weights |
| --- | --- | --- |
| U | upstream, best of 4 and 8 threads | upstream |
| A | ATE | upstream |
| P | ATE | today's packing build |
| F | ATE | packed for n = 1, upstream for n > 1 |
| K | ATE | packed batch kernel (only if built) |

4. Order U A P F, then F P A U. Record ms per cycle and per part, free memory and page faults. The
   timing tool counts single-token steps only and needs extending.
5. Also record the 4 chosen experts per layer for each position: this measures overlap and replaces
   the random-routing assumption in section 4.
6. Quality: compare output scores at every position with U (largest difference, same top token). Run
   U twice to get the noise floor.

### Test B: end to end with drafting

- `llama-server`, 10 fixed prompts (4 code edits, 3 new code, 3 conversation), at about 4K context,
  temperature 0, fixed seed.
- Modes: no drafting; `ngram-mod`; `draft-eagle3` or `draft-mtp` if a compatible draft model exists.
  The commit supports both types (`common/speculative.cpp:75-80`); a draft model needs a download,
  to be approved first.
- Count only verified tokens over wall time, including drafting, rejected drafts and rollback. Record
  drafted, accepted and width per cycle.
- Quality: output identical to no drafting; otherwise report the first difference and the score gap.
  Run the tests of the code prompts.

## 4. Break-even

`tok/s = E / (T(n) + D)`, with `E = 1 + p + ... + p^(n-1)` emitted tokens per cycle (**ASSUMED**
independent acceptance p), `T(n)` the verification time and `D` the drafting time.

`T(1) = 159.7 ms` is **MEASURED** (6.26 tok/s, ATE attention). For wider batches (**CALC**, random
routing **ASSUMED**): experts per layer are `32 x (1 - (7/8)^n)`, extra expert bytes are read at
25 GB/s. Extra compute is left out, so **every figure is a best case**. The bar to beat is 7.3
(packed single tokens), or 6.26 without packing.

### With free drafting (`ngram-mod`, D about 0)

"Plain" is upstream's batch path (the recommended setup). "Packed" is the batch kernel not yet built.

| Width | T plain / packed | p to beat 7.3, plain / packed | p to beat 6.26, plain |
| --- | --- | --- | --- |
| 2 | 204 / 182 ms | 0.49 / 0.32 | 0.28 |
| 4 | 277 / 254 ms | 0.55 / 0.49 | 0.45 |
| 8 | 376 / 353 ms | 0.65 / 0.62 | 0.58 |

| tok/s, plain | p = 0.5 | p = 0.7 | p = 0.9 |
| --- | --- | --- | --- |
| Width 2 | 7.3 | 8.3 | 9.3 |
| Width 4 | 6.8 | 9.1 | 12.4 |
| Width 8 (likely compute-bound, so optimistic) | 5.3 | 8.4 | 15.2 |

### With EAGLE-3

External figures: [the model card](https://huggingface.co/RedHatAI/gpt-oss-20b-speculator.eagle3),
coding prompts, greedy, vLLM on a GPU. 2.29 is 3 drafted tokens (width 4). Other task types on the
card are lower (1.88-2.22 at width 4). Not a measurement of this setup.

**CALC** drafter cost from its config and file size: each drafted token reads about 0.55 GB (its
64,000-word output table and one layer, 16-bit), about 22 ms.

| Drafted | Width | E (card, coding) | D | tok/s plain | tok/s packed | tok/s if experts fully shared |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 1.65 | 22 ms | 7.3 | 8.1 | 9.1 |
| 2 | 3 | 2.06 | 44 ms | 7.2 | 7.8 | 10.1 |
| 3 | 4 | 2.29 | 66 ms | 6.7 | 7.1 | 10.1 |
| 5 | 6 | 2.52 | 110 ms | 5.7 | 6.0 | 9.3 |

- With the recommended setup the best case is **7.3 against 7.3: no gain**.
- The shortest draft is best here, the opposite of a GPU setup.
- **CODE** The commit can run it for gpt-oss: `draft-eagle3` exists, `src/models/openai-moe.cpp:76`
  exposes the hidden states it needs, and the converter accepts `Eagle3DraftModel`. Untried. It needs
  a 1.71 GB download (approval required).

### What 20 tok/s would need

- A cycle must take `E x 50` ms. At the card's best (E = 2.75) that is 137 ms, less than one position
  takes today. **EAGLE-3 does not get there.**
- It needs nearly free drafting, about 3.2 emitted tokens per cycle (p of 0.85 at width 4), mostly
  shared experts (so the cycle stays near 160 ms), **and** compute that fits. My compute estimate for
  width 4 is 120-200 ms, so this is marginal at best. Width 8 (240-400 ms of compute) cannot.
- Faster RAM (2400 instead of 2133) would cut at most about 11% from T.

## 5. Build or stop

**Stop** building for weight reuse as such.

**First change (small):** let upstream handle batches of 2 or more; keep packing for single tokens.
Keep it only if test A shows F at least as fast as P; the code allows for that but does not prove it. Check guessing against
one-at-a-time decoding again, since the two paths then round differently.

**First new kernel, only if test A shows width 4 is memory-bound:** a packed batch kernel (unpack once
per block, multiply all vectors). Better than upstream in one respect: 23% fewer BF16 bytes per cycle.
**Drop it if** at width 4 it is not at least 13 ms (about 5%) faster than the best of U, A, F in both
rounds, or if any top token differs from U beyond U's own repeat noise.

**If width 4 is compute-bound instead:** look at the expert path (matrix-matrix for tokens that share
an expert).

**Transfer to Qwen4:** the replay test, the cycle model, and the overlap and acceptance measurements
carry over. BF16 packing does not (the plan lists Q8_0 projections and head), nor do the MXFP4
findings; Qwen4's recurrent state also makes rollback a different cost. Its Q8_0 paths need their own
reading of the code.

## The three highest-value tests, in order

1. **Fixed replay at 4K, U / A / P / F at widths 1, 2, 4, 8.** Settles whether batches are memory or
   compute bound, and whether ATE's batch path hurts.
2. **Expert overlap and acceptance on real prompts.** These two numbers decide whether 20 is possible.
3. **End-to-end drafting** with the best configuration.

## External source

- [RedHatAI/gpt-oss-20b-speculator.eagle3](https://huggingface.co/RedHatAI/gpt-oss-20b-speculator.eagle3):
  config, file list and acceptance table (weights not downloaded)
