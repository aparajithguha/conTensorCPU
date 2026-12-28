# Audit of the revised ATE plan (PROJECT_PLAN.md), 2026-12-23

Labels: **MEASURED** (on this NUC, or read from a file, source or model card),
**CALCULATED** (arithmetic on measured values), **GUESSED** (assumption).

## Summary

- The revised weight ledger is **correct**. My earlier 2.212 GB per token was wrong, and the
  9.1, 15.2 and 17.5 tok/s estimates built on it are withdrawn.
- The revised speculation table is **too optimistic**: it leaves out drafting cost and
  arithmetic, and its 90% acceptance is higher than the drafter's own published results.
- **20 tok/s:** not credible for general generation. Open only for copy-heavy code edits.
- **30 tok/s:** not credible on this NUC.
- **Plain decoding:** about 7 to 8 tok/s. The plan's 8 tok/s minimum is now at risk.
- **Keep the architecture's first step** (measure upstream llama.cpp first). Change the
  targets and drop work that already exists upstream.

## 1. Weight ledger

**MEASURED** from the header of the pinned GGUF (revision `3260a77d`): 911 tensors, sizes
consistent with every offset, 23.653 GB of tensor data. No weights were saved or loaded.

| Group, per plain decode position | GB | Matches plan |
| --- | ---: | --- |
| Gated DeltaNet | 1.078 | yes |
| Routed experts (8 of 256, 40 layers) | 0.630 | yes |
| Vocabulary head (Q8_0) | 0.540 | yes |
| Gated residual mixers | 0.366 | yes |
| Sparse attention | 0.316 | yes |
| Shared experts, routers, n-gram (PLE) projections | 0.260 | yes |
| **Total** | **3.190** | yes |

Shared 2.560 GB, routed 0.630 GB. No double counting or material omission found.
The MTP block (0.594 GB stored) is correctly excluded from plain decoding.

- **94% of shared bytes are Q8_0** (2.401 GB).
- **Experts are mixed formats**, not plain Q4_K: stored Q4_K 7.25, Q5_K 8.86, Q6_K 1.76,
  IQ4_XS 2.28 GB. My synthetic expert tests used Q4_K only.
- Arithmetic per position: **3.32 GMAC** (CALCULATED), of which experts 1.01.
- **Logical bytes** are the table above. **DRAM traffic** was not measured; expect these
  bytes plus about 0.13 GB of recurrent state and some KV traffic (GUESSED).
- **SSD traffic:** 16 n-gram rows per token (MEASURED in source: (3 - 1) x 8). Each row is
  72 bytes, so about 1.2 KB logical and up to 64 KB if every row costs a 4 KB page.
  My workload file said 8 rows; that was wrong.

## 2. 20 and 30 tok/s budgets

The plan's arithmetic is right: 3.190 GB / 27 GB/s = 118.1 ms = 8.46 tok/s; four and eight
positions at 90% give 18.7 and 21.7 weight-only. Three things are missing.

**a) 27 GB/s is optimistic for this file.** ggml Q8_0 matrix-vector on a 615 MB matrix ran
at 23.5 GB/s (MEASURED). At that rate plain decoding is 7.4 tok/s, weight-only.

**b) Drafting costs time.** One MTP draft token reads 0.602 GB and needs 0.59 GMAC, mostly
because it uses the 248,320-word output head (MEASURED: `graph_mtp` uses `model.output`).

**c) Arithmetic is as large as memory at eight positions.** 8 x 3.32 = 26.6 GMAC, or 266 ms
at 100 GMAC/s (about what ggml managed on the NUC with a batch of 8), against 262 ms of
weight streaming.

CALCULATED, 90% acceptance (GUESSED), 27 GB/s, 100 GMAC/s, state update excluded:

| Positions | Emitted per cycle | Plan's figure | With arithmetic, full overlap | Plus MTP drafting |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.90 | 13.5 | 13.5 | 11.7 |
| 4 | 3.44 | 18.7 | 18.7 | 13.7 |
| 8 | 5.70 | 21.7 | 21.4 | 13.5 |

**Published acceptance is lower than assumed.** The DFlash2 card reports 3.91 tokens per
8-position step on coding prompts and 4.35 pooled (MEASURED by its authors, on an NVFP4
target on server GPUs, not on this GGUF).
[Card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

With 3.91: at best 3.91 / 0.266 s = **14.7 tok/s** before drafting, and about **13** with a
240 MB Q4 drafter plus one read of the output head (GUESSED draft cost).

**Expert locality cannot fix this alone.** Even if all 8 positions picked the same experts,
the 26.6 GMAC remain, so 3.91 tokens still cap near 14.7 tok/s.

What the targets need with 3.91 accepted per cycle:

| Target | Cycle budget | Compute needed |
| --- | ---: | ---: |
| 20 tok/s | 195 ms | 136 GMAC/s |
| 30 tok/s | 130 ms | 204 GMAC/s |

The best int8 rate measured on this CPU, entirely in cache, was 158 GMAC/s. So 30 exceeds
the processor, and 20 would need 86% of its peak on out-of-cache mixed formats.

**Evidence that would make a target credible**, all measured on the same prompts:
tokens emitted per cycle of at least 5.5 for 20 tok/s, with an 8-position cycle under
275 ms. For 30 tok/s, essentially every draft accepted and the cycle under 265 ms.

**Rollback:** not costed by anyone yet. The graph has a convolution-state replay path;
`docs/speculative.md` does not describe rollback for hybrid models. Must be measured.

## 3. CPU translation layer: what upstream already has

| Proposed work | Upstream status | Source |
| --- | --- | --- |
| Fused Gated DeltaNet | **Exists**, CPU kernel uses ggml's SIMD vector routines | [#19504](https://github.com/ggml-org/llama.cpp/pull/19504), `ggml-cpu/ops.cpp` |
| Fused gated residuals | **Exists** (`dsv4_hc` ops) | [qwen4exp.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp) |
| Sparse attention over selected rows | Row selection has a CPU op; the row-list attention kernel is described as GPU-only | [#33007](https://github.com/ggml-org/llama.cpp/pull/33007) |
| Tiled Q8_0 batched multiply | **Exists** (llamafile AVX2 kernel) | `ggml-cpu/llamafile/sgemm.cpp` |
| AVX2 repacking | Q4_0, Q4_K, IQ4_NL, MXFP4 **only** | [repack.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.cpp) |
| n-gram table left on SSD | **Exists** (`--lazy-mode`, on for tensors over 4 GiB) | `common/arg.cpp` |

So my earlier statement that a faster state-update routine had to be written was wrong. The
26 ms I measured came from generic operations that llama.cpp does not use.

**Real gaps:** no AVX2 repacked kernel for Q8_0, Q5_K, Q6_K or IQ4_XS. That covers the shared
weights and about 64% of expert bytes. A kernel changes arithmetic speed, not bytes, so:

| Change | Possible saving per 8-position cycle (GUESSED) | Saving in plain decode |
| --- | --- | --- |
| Faster Q8_0 batched kernel (1.2 to 1.4x) | 30 to 50 ms of about 266 ms of arithmetic | none, memory-bound |
| Q5_K / Q6_K expert kernels (1.5x) | about 17 ms | none |
| More fusion of DeltaNet or residuals | unknown, profile first | small |

**Parity check:** compare each kernel with ggml's reference on the real shapes, then compare
logits on fixed prompts with a stated tolerance. Do not require identical tokens between
one-position and batched paths without first checking that upstream itself gives them.

## 4. Phase 1B: smallest useful benchmark

Fixes needed to the plan first:

- The second 1 TB drive is **not** a SATA SSD. It is a Toshiba MQ01ABD100 hard disk
  (MEASURED). Put the model on C: or D: (NVMe).
- The download is **35.2 GB**, not about 24 GB as I said: 23.66 + 11.52 GB. Plus 0.24 GB
  for a [Q4 DFlash2 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF)
  (a third-party conversion).
- **RAM is tight:** 25.8 GB was free on the NUC, the main shard is 23.66 GB. Log committed
  memory and page faults; a paging run is not a result.

Build: a llama.cpp Windows CPU build from 2026-12-16 or later, which includes
[#33695](https://github.com/ggml-org/llama.cpp/pull/33695). Record the commit.

1. **Plain decode:** `llama-bench` at depth 4096, 4, 6 and 8 threads, with and without
   `--no-repack`. One warm-up discarded, three runs.
2. **Modes:** `llama-server`, 10 fixed coding prompts (5 editing existing code, 5 new code)
   with a filled 4K context: `--spec-type none`, `ngram-mod`, `draft-mtp`, `draft-dflash2`.
   Same target and sampling. Record tokens/s, drafted, accepted, time to first token.
3. **Parity:** repeat greedy, compare token sequences and report the first divergence.

Telling the limits apart:

- **Compute or memory:** cap the maximum processor state at about 80% in the Windows power
  plan and rerun one case. Speed that falls with the clock is compute-bound; unchanged
  speed is memory-bound. Restore the setting afterwards.
- **I/O:** rerun the same prompt and watch disk read bytes and page faults.
- **Expert overlap** needs a small program using llama.cpp's evaluation callback. Build it
  only if step 2 shows speculation is worth improving.

## 5. Verdict

**Keep:** real baseline on upstream first; extend llama.cpp; quality rules; counting only
verified tokens.

**Change:** treat 20 as a target for copy-heavy editing only and 30 as withdrawn for this
machine; remove DeltaNet and residual fusion from Phase 2 as already done; defer the expert
locality engine and Phase 5; correct the drive in the hardware table.

| Rank | Experiment | Justifies building | Changes the recommendation |
| ---: | --- | --- | --- |
| 1 | DFlash2, MTP and n-gram on coding prompts | 5.5 or more tokens per cycle with cycle under 275 ms | 15 tok/s or less on edit prompts: stop pursuing 20 on this NUC |
| 2 | Plain decode baseline | 7 to 8.5 tok/s and memory-bound, as calculated | Under 5: find the cause (paging, unrepacked formats) before anything else |
| 3 | 8-position cycle time, compute against memory | Compute exceeds memory time: write Q8_0 AVX2 kernel | Memory-bound: write no kernels |

Rank 2 is run first because it is the simplest; rank 1 decides the project.

## Feasibility on this exact NUC

- **20 tok/s: no for general generation** (CALCULATED from NUC rates and published
  acceptance). Possible on edits that mostly copy existing text, where n-gram drafting is
  free and nearly always right; the ceiling there is about 30 before overheads (GUESSED).
  Not measured.
- **30 tok/s: no.** It needs about 204 GMAC/s at published acceptance, above the measured
  158 peak, or near-perfect drafting sustained with no overhead.

## Not verified

- Actual DRAM traffic, and any speed of this model on this NUC.
- DFlash2 acceptance with this GGUF, and how llama.cpp computes the head when drafting.
- CPU speed of the fused DeltaNet op, and of Q5_K, Q6_K and IQ4_XS kernels.
- Whether the CPU sparse attention reads only the selected rows.
- Rollback cost.
- Pull requests were checked from their pages, not their full diffs.
