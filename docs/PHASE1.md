# Phase 1: maths reference, ggml baseline and speed estimator

Status on 2026-12-23 (version 0.2.2): **run on the NUC; all 63 maths checks pass there.**
No model weights are downloaded or loaded. Model shapes come from each model's published
`config.json`.

## Run it on the NUC (ready-made program, nothing to install)

1. Copy `ate-phase1-nuc.zip` to the NUC and extract it to a new folder, for example `C:\ate2`.
2. Close browsers and other heavy programs. About 4 GB of free memory is needed.
3. In PowerShell:

```powershell
cd C:\ate1
.\scripts\run_phase1.bat
```

It takes roughly 5 to 10 minutes and writes no large files. Send back the `reports` folder.

## Commands added

| Command | What it does |
|---|---|
| `ate validate` | Runs each operation in ggml and in an independent reference, compares against a fixed limit, and checks the model size formulas |
| `ate benchmark tensor` | ggml on synthetic weights larger than the cache: matrix products in several formats, expert layers, output head, state update, attention |
| `ate estimate --profile F [--tensor F]` | Estimated time per token by component, drafting at hypothetical acceptance rates, and what each available change would add |

## What has been verified

- `ate validate`: 63 of 63 pass on the ARM and AVX2 builds. It covers F16, Q8_0, Q4_0,
  Q4_K and MXFP4 decoding (identical to ggml's), matrix products in both weight layouts,
  large sums, odd sizes, thread-count independence, normalization, activations, residual
  addition, causal attention, full and partial position encoding, sparse (indexed)
  attention, expert routing in Q4_K and MXFP4, lookup, recurrent state update and output
  projection.
- The checks were tested by planting 14 deliberate bugs in a copy of the code (kernels,
  references, size formulas, estimator). All 14 were caught.
- The estimator is checked against the same sums done by hand, and refuses a benchmark
  from a different processor, a file that is not a benchmark, and malformed model shapes.
- The synthetic data is bit-identical between those two builds (fingerprint checked).
- Size formulas against the model cards: total within 1.2% and active within 4.3%.
- Automated tests pass on both builds. AddressSanitizer and ThreadSanitizer report nothing.
  UndefinedBehaviorSanitizer reports misaligned reads inside ggml's ARM kernels only.
- Windows program: cross-built, imports only system libraries, contains AVX2 code and no
  aligned 256-bit memory moves (the compiler defect noted in Phase 0). Version
  0.2.1 ran on the NUC (Windows).

## What the recheck fixed

The first Phase 1 package had these faults:

- It said ggml has no MXFP4 on the CPU. It does. gpt-oss was measured in the wrong format.
- A model file with a bad shape could stop the program with no useful message.
- The estimator accepted a benchmark from another computer.
- It used the slowest drive's lookup delay, sped up compute when only memory got faster,
  and ignored the growth of the conversation cache at long context.
- Saved validation reports lost their pass/fail column.
- Sparse attention and the partial position encoding Qwen uses were not checked.

## NUC results (i5-8259U, 32 GB at 2133)

**Superseded for Qwen4.** The speed estimates below undercount the model's weights (2.21 GB
per token against 3.19 GB read from the real file). Use `docs/GPT_PLAN_REVIEW.md`.

Estimates built from ggml measurements on the NUC, 4096 tokens of context. They are
**not token-speed measurements**; no model has been run.

| Model | Plain | Best drafting case | RAM 2400 + 4-bit file + faster state update |
|---|---|---|---|
| Qwen4-35B-A3B | 9.1 tok/s | 10.2 (90% accepted) | 15.2 plain, 17.5 drafting |
| Gemma 4 26B-A4B | 8.9 | no built-in drafter | 11.7 (no state update) |
| gpt-oss-20b | 9.3 | no built-in drafter | 10.4 (RAM 2400 only) |

- The limit is memory. Qwen4 reads about 2.2 GB per token; at 27 GB/s that is at most
  about 12 tokens per second before any arithmetic or state update.
- Qwen4's recurrent state update took 0.85 ms per layer in ggml, 26 ms per token, about
  five times what memory speed would need. A dedicated routine might remove most of
  that. It has not been written or tested.
- The lower-precision 4-bit file has not been tested for answer quality.
- **Exit gate:** 20 to 30 tokens per second is not supported for these models on this
  machine. The plan's own targets (8 minimum, 10 primary, 15 stretch) are plausible:
  8 as it stands, 10 and 15 only with the changes above.

### Cache fault found in the first NUC run

The i5-8259U has 128 MB of extra cache for its graphics unit. The 75 MB test matrix fitted
in it and reported 47 GB/s, faster than the RAM. Larger matrices in the same run showed
23 to 27 GB/s. Since 0.2.2 the test matrices are 512 MB and the estimator never assumes
weights stream faster than RAM reads. The figures above are recomputed from the 0.2.1
measurements with this correction (`reports 2/nuc-estimate-corrected.txt`).

## Known limits

- The estimator adds steps one after another. It does not include tokenizing, sampling,
  graph building, tensor copies other than the drafting undo copy, or vision parts.
- Q4_K_M files are larger than plain Q4_K. The estimator scales all weight traffic by the
  ratio of published file size to plain size; where the extra bytes sit is unchecked.
- Not modelled or checked: Qwen4's gated residual and depthwise convolution, the n-gram
  hashing, gpt-oss's activation clamp and rope scaling.
- Gemma's expert width (704) does not fit Q4_K blocks, so that one matrix uses Q4_0.
- Energy use and cache hit rates are not measured. Temperature is not read. Clock speed
  is recorded beside tensor timings on Windows only.
- The integrated GPU is not used by any estimate.
- Microsoft's compiler is untried.

## Building from source

```bash
sh scripts/fetch_ggml.sh
cmake -S . -B build
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

On Windows without `sh`, fetch ggml with:

```powershell
git clone --depth 1 --branch v1.3.0 https://github.com/ggml-org/ggml third_party\ggml
```
