# Adaptive Tensor Engine (ATE) — Open-source inference engine plan

ATE is an open-source, CPU-first inference engine for running local GGUF models on commodity hardware. Users should be able to install it, load a supported model, run it from a CLI or local API, and measure what adaptive execution changes on their own machine. ATE starts with llama.cpp and ggml for model loading, execution, and sampling, and adds a portable layer for profiling, kernel selection, and scheduling.

**Current decision.** The NUC8i5BEH is the first reference system. Phase 1B is ready for its first full NUC run. Use the pinned Ollama GPT-OSS 20B model to measure whether a single CPU request at a filled 4K context can deliver **20 generated tokens/s**. [Run instructions and result definitions](docs/PHASE1B.md) · [Windows ZIP](dist/ATE-Phase1B-NUC.zip)

The strongest matched eight-thread result is **4.76 → 6.26 tok/s** with grouped attention. A later 4K packing comparison measured **6.21 → 6.97 tok/s**. A separate approximate vocabulary experiment reached **8.23 tok/s** from 7.12. These are separate decode benchmarks. Keep all token scores available for Phase 1B and measure actual generation with the full vocabulary. [Attention](reports%203/nuc-attn-llama-bench.md) · [Packing](docs/PHASE2.md) · [Vocabulary experiment](docs/SPEEDUP_OPTIONS.md)

Qwen4-35B-A3B on the pinned NUC configuration remains a separate research question. Establish a measured baseline with both shards before predicting throughput. The current CLI estimate of 9.1 tok/s uses the superseded 2.21 GB/token estimate. Use the 3.19 GB weight inventory in Section 2 for feasibility calculations until the estimator is corrected. Reserve 20 tok/s for an initial copy-heavy editing experiment. Reopen 30 only if measured whole-cycle costs and acceptance support it. [Weight audit](docs/GPT_PLAN_REVIEW.md)

## 1. Project objective

Build one inference runtime for dense and mixture-of-experts models. Select execution paths from detected hardware capabilities and the operations in the loaded model. Offer a baseline mode that uses upstream execution and an adaptive mode that applies verified ATE optimizations. Both modes use the user's chosen model weights and sampling settings.

### Reference hardware

| Component | Configuration |
| --- | --- |
| Development machine | MacBook Air M1, 16 GB unified memory |
| First validation machine | Intel NUC8i5BEH |
| Processor | Intel i5-8259U, AVX2/FMA/F16C, 128 MB eDRAM |
| CPU | 4 cores, 8 threads |
| Integrated GPU | Intel Iris Plus 655 |
| RAM | 2 × 16 GB DDR4, configured at 2133 MT/s, modules rated for 2400 MT/s |
| Storage | Approximately 1 TB NVMe across C: and D:, plus a 1 TB Toshiba SATA hard disk |
| NUC operating system | Windows |
| Dedicated GPU | Not required |

### Public platform targets

| Platform | First coverage target |
| --- | --- |
| Windows and Linux x86-64, Intel and AMD | Portable CPU execution and a tuned AVX2 path where AVX2, FMA, and F16C are available |
| macOS and Linux ARM64 | Upstream CPU execution with NEON or other SIMD selected when supported by the build and host |
| x86-64 without AVX2 | A compatible baseline build and a full-model fallback test on hardware or a VM with AVX2 masked |
| Systems with an iGPU or other supported accelerator | Optional execution where the driver and required operations pass an end-to-end test |

These are coverage targets. Publish a versioned compatibility matrix with the OS, CPU architecture and features, model family, GGUF quantization, execution path, and test status. Use a smaller representative checkpoint when a validation host lacks enough RAM for the 35B reference model. Check CPU support before dispatching to an optimized kernel. [Upstream build options](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)

### Performance objectives

| Objective | Target | Workload |
| --- | --- | --- |
| Primary development benchmark | Repeatable gain over tuned llama.cpp with matched quality | GPT-OSS 20B on the NUC, one request, filled 4K context |
| Phase 1B feasibility screen | 20 emitted tok/s with greedy output parity | GPT-OSS 20B, edits and mixed workloads reported separately |
| Qwen4 follow-up | Measure plain decode first, then test 20 tok/s on copy-heavy edits | Pinned two-shard GGUF, CPU only |
| Wider Qwen4 research | Reassess after measuring acceptance and total cycle cost | Same checkpoint and device |
| Stability validation | 60 min | Continuous inference testing |

### Target model families

- GPT-OSS 20B, the primary development benchmark on the NUC.
- Qwen4-35B-A3B, Unsloth `UD-Q4_K_M`, the separate 20 tok/s feasibility NUC research workload.
- Gemma 4 26B-A4B.
- Other supported MoE architectures.
- Smaller and larger dense architectures.

Use GPT-OSS to develop and validate MXFP4 expert reuse and batched verification, Qwen4 to test hybrid attention and recurrent rollback, Gemma to validate another attention and routing design, and a dense checkpoint to validate the shared matrix path. Accept GGUF models through the pinned upstream loader. Publish baseline and adaptive coverage separately for each tested combination, with performance measured on its own hardware.

### Pinned GPT-OSS benchmark file

Use the same Ollama `gpt-oss:20b` blob as the earlier NUC runs. Its SHA-256 is `8ecb5d4ad6172c63f9cbf1a07a04e525985a8a11a6e516da02b674c4010de716`. The file is about 12.83 GiB and uses MXFP4 experts with BF16 attention projections and vocabulary head. Use this exact file for baseline and adaptive runs. Record the runtime revision, settings, and any separate drafter. [NUC model and baseline record](reports%203/nuc-gpt-oss-llama-bench.md)

### Pinned Qwen4 checkpoint

Use both shards of `unsloth/Qwen4-35B-A3B-GGUF` at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`. The first shard is 23,664,328,800 bytes and includes the MTP layer. The second shard is the approximately 11.52 GB IQ4_NL n-gram embedding table required by the target. Record the local hashes and retain the same target weights, quantization, and embedding table for every Qwen4 comparison. Run the Qwen4 research benchmark in text-only mode. An external draft model may propose tokens while the pinned Qwen4 target verifies them. [Main GGUF shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) · [N-gram GGUF shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf)

## 2. Benchmark evidence and performance budgets

### Measured GPT-OSS development baseline

At a filled 4K context, the same llama.cpp executable and GPT-OSS target file produced these CPU-only results. The switch was `ATE_ATTN`, with three repetitions per configuration. [NUC benchmark](reports%203/nuc-attn-llama-bench.md)

| Threads | Standard tok/s | ATE attention tok/s |
| --- | ---: | ---: |
| 4 | 4.47 ± 0.05 | 5.91 ± 0.04 |
| 8 | 4.76 ± 0.12 | 6.26 ± 0.07 |

The separate Ollama chat smoke test measured **5.19 tok/s** on a short prompt. Use the controlled A/B as the reference for the attention gain. The single-position timing probe estimated **3.723 GB of logical reads per token** from tensor sizes. Its packed estimate of about **3.16 GB** applies to single-position execution. The current multi-position path uses unpacked BF16 weights, so the packing savings need their own verification-batch test. [Ollama run](reports%203/nuc-gpt-oss-llama-bench.md) · [Timing and packing details](docs/PHASE2.md)

### Measured NUC inputs

| NUC probe | Saved result |
| --- | --- |
| RAM read / prefetched read / synthetic quantized dot | About 24 / 29.5 / 27.0 GB/s |
| Synthetic Qwen4 expert layer, plain / repacked, one position | 0.676 / 0.639 ms |
| Synthetic Qwen4 expert layer, repacked, four positions | 2.343 ms |
| Simplified recurrent-state update, one layer | 0.847 ms |
| Iris Plus 655 OpenCL read / dispatch and wait | 24.0 GB/s / 95 μs |

The 47.1 GB/s and 97.9 GMAC/s figures used a roughly 75 MB matrix. This can benefit from the NUC's cache hierarchy. Remeasure sustained rates with the actual tensor formats and a working set larger than cache. The expert repacking comparison is a microbenchmark with different recorded effective clocks. Use a matched A/B test before assigning its entire difference to layout. The generic recurrent update is a proxy. Time the fused Gated DeltaNet path in the real graph. [NUC memory report](reports%202/nuc-memory.json) · [NUC tensor report](reports%202/nuc-tensor.json) · [NUC GPU report](reports%202/nuc-gpu.json) · [Upstream Gated DeltaNet operation](https://github.com/ggml-org/llama.cpp/pull/19504)

### Calculated Qwen4 weight traffic

The pinned main shard has 911 tensor entries. The inventory was calculated from the tensor shapes and quantization block sizes, with offsets checked against the file size. The table counts one logical use of each main-model weight per ordinary decode position, one input embedding row, and eight of 256 routed experts per layer. It excludes the optional MTP block, the n-gram table reads, KV and recurrent state, and graph intermediates. Actual DRAM traffic depends on residency, reuse, and kernel behavior. [Qwen4 config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [Upstream Qwen4 graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp)

| Main-model weight group | Logical GB per plain decode position |
| --- | ---: |
| Gated DeltaNet, including projections, convolution, and gates | 1.078 |
| Routed experts | 0.630 |
| Vocabulary head, Q8_0 | 0.540 |
| Gated residual mixers, mainly Q8_0 | 0.366 |
| Sparse-attention projections and norms | 0.316 |
| Shared experts, routers, and embedding projections or lookup | 0.260 |
| **Total** | **3.190** |

Of the 3.190 GB, **2.560 GB** is shared across decode positions and **0.630 GB** depends on expert routing. Gated DeltaNet and the vocabulary head account for about half the total. The old **2.212 GB/token** estimate applied a file-wide scaling factor to an incomplete graph. Its **9.1**, **15.2**, and **17.5 tok/s** estimates are superseded. The old recurrent and attention allowance of about **0.178 GB** can be used for sensitivity analysis only. Upstream Qwen4 uses a compressed sparse-attention indexer, and actual cache traffic and rollback cost vary with context and implementation. The n-gram table has 16 logical lookups per token. Physical SSD reads depend on page reuse and the runtime's lazy-loading policy. [Previous estimate](reports%202/nuc-estimate-corrected.txt) · [Estimator source](planner/estimate.cpp) · [Sparse attention over selected KV rows](https://github.com/ggml-org/llama.cpp/pull/33007)

### Calculated Qwen4 bandwidth budgets

Dual-channel DDR4-2133 has a raw transfer rate of `2,133 million transfers/s × 8 bytes × 2 channels = 34.128 GB/s`. Use **27 GB/s** as a scenario based on the synthetic dot probe. Streaming **3.190 GB** once at that rate takes **118.1 ms**, a weight-only ceiling of **8.46 tok/s** under that assumption. If the runtime also transfers 0.178 GB of state and attention data, the scenario gives about **124.7 ms** before other overhead. These budgets use decimal GB.

| Sustained target | Total time per output token | Maximum traffic per output token at 27 GB/s | With 5 ms of non-overlapped work |
| --- | ---: | ---: | ---: |
| 20 tok/s | 50.0 ms | 1.350 GB | 1.215 GB |
| 30 tok/s | 33.3 ms | 0.900 GB | 0.765 GB |

### Qwen4 speculative verification scenarios

**GUESSED inputs.** Each position independently routes to a uniformly selected set of eight of 256 experts. The probability of accepting each proposal given that every previous proposal was accepted is 90%. Every shared weight and every routed expert tile is streamed once per cycle. Real routing can be correlated, and real draft acceptance varies by workload. [EcoSpec expert-scattering analysis](https://arxiv.org/abs/2607.12696)

**CALCULATED.** For `n` verification positions including the anchor, the expected unique expert count per layer is `U(n) = 256 × [1 − (1 − 8/256)^n]`. Expected emitted tokens per cycle are `1 + p + … + p^(n−1)`. The weight-only cycle model is `2.560 + 0.630 × U(n)/8 GB`.

| Verification positions | Expected emitted tokens per cycle | Weight GB per cycle | Weight streaming at 27 GB/s | Weight-only ceiling |
| --- | ---: | ---: | ---: | ---: |
| 2 | 1.900 | 3.80 | 140.7 ms | 13.5 tok/s |
| 4 | 3.439 | 4.96 | 183.8 ms | 18.7 tok/s |
| 8 | 5.695 | 7.08 | 262.2 ms | 21.7 tok/s |

At 20 tok/s, four positions have a **172 ms** cycle budget and eight have **285 ms**. Adding the illustrative 0.178 GB of state and KV traffic once per cycle reduces the remaining budget for eight positions from about **23 ms to 16 ms**. At 80% conditional acceptance, eight positions emit **4.161** tokens per cycle and their weight-only ceiling falls to **15.9 tok/s**. These scenarios motivate measuring draft coverage, reuse, and compute cost together. They do not establish achieved throughput.

## 3. Final proposed architecture

- CLI and local OpenAI-compatible API for inference, hardware inspection, and benchmarking
- **ATE Adaptive Execution Controller** — Hardware-aware optimization and scheduling
  - **Tensor Execution Engine** — CPU translation layer, fused kernels, and backend dispatch
  - **Multi-Token Engine** — Candidate generation and verification
  - **Expert Locality Engine** — Routing observation and weight reuse
  - **Hardware Cost Planner** — CPU and optional accelerator placement
  - **Memory Residency Engine** — Memory budgeting, caching, and backing storage
  - **Thermal Governor** — Power, temperature and responsiveness
- **llama.cpp + ggml** — Model graphs, existing kernels, GGUF, sampling and architecture adapters
- **CPU** — Primary compute
- **Integrated GPU** — Optional acceleration
- **System RAM** — Resident weights, execution state, and scratch buffers
- **Local storage** — Model files and on-demand access where the model and runtime support it

Extend a pinned llama.cpp and ggml integration so model support, GPU backends, and reference behavior can follow upstream. Keep the ATE planner, kernel selection, and benchmark reporting behind narrow interfaces. Each upstream upgrade should pass the portable build and model compatibility tests before it becomes the next baseline.

### CPU translation layer

Translate the existing GGUF tensors and upstream operations into CPU execution plans. Match a kernel to the operation, tensor layout, quantization format, shape, execution phase, and CPU capabilities. Reuse ggml's repacking and fused operations where they cover the workload. For custom paths, repack the original quantized blocks outside the decode loop, keep their values and scales, and bound the memory used by alternate layouts. Unsupported operations use the upstream path with compatible buffers and state. If ATE cannot safely mix the paths, use the upstream graph for that request. [ggml CPU repacking](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.cpp)

### Cache-aware weight reuse

Use the existing engines for cache-aware execution. Start with the GPT-OSS BF16 projections and vocabulary head and extend the same design to MXFP4 experts and other validated formats when the measurements justify it.

| Existing engine | Responsibility |
| --- | --- |
| Tensor Execution Engine | Store a model-owned lookup for packed weight blocks, with a compatible layout and bounded memory use. Resolve the buffer when planning the operation and release it with the model. Tile and align the weights for the current CPU. Load or unpack a tile once and apply it to every position that can reuse it while it is in cache. |
| Expert Locality Engine | Reuse ggml's expert-to-position mapping for the target model's actual routes. Feed all eligible positions for an expert through the same tile, preserving routing and aggregation. Record distinct experts and byte-weighted reuse for each verification width. |
| Multi-Token Engine | Provide a causally correct verification batch and choose widths from measured draft and verification cost. Include rejected positions and rollback or replay when evaluating whether a wider batch pays off. |

Choose tile sizes from the host's cache, SIMD capabilities, and measured kernel time. Apply only layouts that preserve the chosen weight values and fit the memory budget. If an operation has an unsupported shape, format, or CPU, dispatch to the upstream path. The current packed path covers one position, so test multi-position execution before assigning it any packing speedup. Keep model-specific details at the adapter or kernel level so another CPU or model can use the same execution plan. [Existing ggml expert mapping](https://github.com/ggml-org/llama.cpp/blob/4aec11771dacb1bb4cdd03a37cfc5021bef799da/ggml/src/ggml-cpu/ggml-cpu.c) · [Current packing patch](patches/llama.cpp-4aec11771-attn-decode.patch)

### Model capabilities and execution modes

- Read model capabilities from upstream metadata and the loaded graph. Track supported weight formats, dense or MoE routing, attention and state types, and the available verification and rollback paths. Gate each optimization on the capabilities it actually needs. Model-specific adapters supply those details through the same interface as other models.
- Build the CPU feature checks and baseline with a portable instruction set. Dispatch to separately compiled AVX2 or ARM64 SIMD paths only after checking host and OS support. Use detected memory capacity, thread scaling, and measured bandwidth to choose budgets and scheduling. The current x86 prototype build selects AVX2 explicitly, so release builds must validate the portable path before claiming support on older CPUs. [Current build configuration](CMakeLists.txt)
- Expose `baseline` and `adaptive` modes with the same input settings. Baseline uses the pinned upstream execution path. Adaptive selects compatible optimizations within the user's resource budget, and reports the selected paths and reasons for falling back. Plain target decoding remains available when a compatible drafter or verified rollback path is unavailable.
- Calibrate using the current machine and model. Reuse local results only when the model, CPU capabilities, runtime build, and relevant settings match. Measure prefill and decode independently because their best batch sizes, thread counts, and backends may differ.

## 4. Phase-wise implementation plan

The hardware and synthetic reports are available, and the first plain GPT-OSS attention A/B is complete. Finish the GPT-OSS verification-width matrix in Phase 1B before choosing the next kernel or scheduling change. Carry portability and fallback checks through the implementation phases and validate the approach on another model after establishing the GPT-OSS results.

### Phase 0 — Hardware intelligence and profiling

Objective: Establish the actual limits of each test machine before tuning model execution.

Build:

- CPU feature and topology detection for Intel, AMD, and ARM64. Check x86 AVX, AVX2, FMA, and F16C where relevant, and ARM64 NEON or other available SIMD paths. Detect when the OS or build cannot use a feature.
- RAM speed, channel configuration and bandwidth detection.
- Cache hierarchy and eDRAM characterization.
- CPU and iGPU temperature and frequency monitoring.
- NVMe and SATA throughput and random-read benchmarks.
- Integrated GPU backend and driver compatibility checks.
- CPU thread scaling and sustained performance measurements.
- Hardware profiling CLI with versioned JSON report export. Distinguish measured capability, reported capability, and unavailable data.

#### Validation gate

- No assumption about unsupported instructions.
- Sustained memory bandwidth established.
- Compute throughput established for relevant quantized operations.
- Thermal saturation behavior identified.
- Reliable hardware capability report generated. CPU-only operation remains available on hosts without an accelerator or optional telemetry.

No pretrained model loading.

### Phase 1A — Mathematical reference and synthetic tensor laboratory

Objective: Establish a correct and realistic tensor execution baseline.

Implement reference tests for:

- Matrix-vector multiplication.
- Matrix-matrix multiplication.
- Quantized dot products.
- Attention operations.
- Normalization and activation functions.
- MoE expert routing and aggregation.
- KV cache and recurrent-state operations.
- Embedding and output projection access.

Use random, validly quantized tensors with actual dimensions from the target model architectures.

Test multiple quantization formats, including GGUF Q4 variants and GPT-OSS-compatible MXFP4.

Run portable and optimized reference checks on x86-64 and ARM64. Exercise missing CPU features, unsupported format or shape combinations, and fallback selection. Keep the hardware-specific test values in fixtures so they can change independently of the dispatch logic.

#### Validation gate

- Numerical agreement with trusted reference implementations.
- Correct output dimensions and memory alignment.
- No crashes or unsupported-instruction errors.
- Full working-set sizes beyond CPU cache capacity.
- Baseline comparison against existing ggml kernels.

No pretrained model loading.

### Phase 1B — GPT-OSS 20B benchmark on the NUC

**Status — Windows benchmark built, hardware result pending.** Run [the single NUC package](dist/ATE-Phase1B-NUC.zip) against the pinned local weights. The result ZIP records the hash, runtime, compiler, CPU, settings, raw timings, token comparisons and per-request traces. [Workload and report guide](docs/PHASE1B.md) · [Source](tools/phase1b/main.cpp)

#### 1. Measure target cost at a filled 4K context

Use one CPU sequence. Compare 4 and 8 threads, each for upstream math (U), ATE attention (A), attention with packed singles and ATE BF16 batch math (P), and packed singles with upstream batch math (F). Disable vocabulary shortcuts and language filtering. Warm every route, request logits at every position, and run two counterbalanced rounds of 30 identical samples per cell. Log fallback counts, median, p95, maximum logit differences, greedy changes, and memory pressure. Measure projections, attention, routed experts and logical weight bytes separately from the timed matrix. Record unavailable hardware counters explicitly.

| Positions per call including the anchor | Maximum draft tokens | Maximum call time for 20 tok/s with perfect guesses and zero overhead |
| ---: | ---: | ---: |
| 1 | 0 | 50 ms |
| 2 | 1 | 100 ms |
| 4 | 3 | 200 ms |
| 8 | 7 | 400 ms |

For a measured call taking `T` ms, 20 tok/s requires at least `T / 50` emitted tokens per call before other work. If `T > 50 × width`, perfect predictions cannot reach 20 at that measured cost. Positive headroom only justifies the next experiment. Never count a verifier position as generated output based on this test.

#### 2. Test real generation and output parity

Run greedy plain decode and prompt lookup at maximum widths 2, 4 and 8 on the same four code edits, three new-code tasks, one reasoning task and two conversations. Keep one thread count per request. Record actual widths, prompt coverage, accepted prefix, setup, verification, rollback, emitted tokens, final-channel output and token parity against both the matched plain path and tuned upstream. Charge lookup, rejected proposals and rollback to wall time. Review task answers and divergence before retaining any speedup.

#### 3. Decide where to invest

- Report the fastest matched plain and lookup paths for all tasks and code edits separately. A high edit score supports an editing workload only. Confirm promising results on held-out tasks and a 60-minute run.
- If verification fits the budget but acceptance is low, test a compatible learned drafter only after bounding its cost. The first package uses local prompt lookup. The earlier no-draft NUC chat provides zero acceptance evidence.
- If widths are too expensive, use the separate profile to identify the largest cost. Prototype packed batch math only if shared projections dominate and the saving could change the result. Require at least 5% gain at width 4 in both rounds against the best existing path, with matched output, before retaining it.
- If greedy tokens diverge, inspect scores, routing and rollback. Treat every affected rate as exploratory pending task checks. Validate functional code results separately. Repeat on a second CPU family and collect missing traffic and thermal measurements before generalizing.

### Phase 2 — Optimized Tensor Execution Engine

Objective: Implement the CPU translation layer where Phase 1B shows a measurable opportunity.

Build and evaluate:

- Fused dequantization and multiplication.
- Profile-guided SIMD dispatch across CPU families, with upstream fallback and equivalent-layout parity checks.
- Cache-aware tiling.
- Model-owned packed buffers and layout selection for supported GGUF types, starting with measured gaps on GPT-OSS and checking those paths against other model shapes.
- Shared weight tiles across GPT-OSS verification positions, starting with its BF16 projections and vocabulary head. Use the 2-, 4-, and 8-position tests to decide whether to extend packing to batched execution and where MXFP4 expert tiling helps.
- Profile Gated DeltaNet and residual paths against current upstream kernels during the Qwen4 research run.
- Reusable memory arenas.
- Intermediate tensor elimination where mathematically valid.
- Thread-pool optimization.
- Dynamic thread-count selection.
- Reduced synchronization and unnecessary copying.

Do not create custom kernels where existing ggml kernels are already faster.

#### Validation gate

- Retain a custom kernel only when it outperforms the strongest comparable baseline.
- Preserve the model's selected quantization and original expert routing, including the pinned Qwen4 quant. Validate logits, output quality, and recurrent-state handling.
- Measure execution time, working set, bytes moved, and energy efficiency. Confirm any reported gain on a full-model run within the host's RAM budget. Recheck correctness on a second CPU family and a second model before generalizing the result.
- Validate performance under sustained thermal conditions.

### Phase 3 — Multi-Token and Expert Locality Engine

#### Most critical research phase

Objective: Establish whether multiple useful tokens can be generated at significantly lower average cost.

Use the GPT-OSS benchmark to measure whether batched verification pays off. A positive result guides the separate Qwen4 20 tok/s feasibility research run.

Develop:

#### 1. Candidate generation

- Lightweight n-gram prediction.
- Existing model-native MTP where supported.
- GPT-OSS EAGLE-3 and other compatible drafters where the benchmark confirms a benefit. Evaluate Qwen4 DFlash2 on the separate Qwen4 run.
- Reuse of repetitive code patterns.

#### 2. Multi-token verification

- Batch candidate verification against the original model.
- Preserve causal attention and state correctness.
- Implement correct rejection and rollback, including Gated DeltaNet and PLE convolution state. Measure both the checkpoint and bounded replay costs used by the selected build.
- Never emit an unverified speculative token as accepted output.

#### 3. Expert locality analysis

- Measure actual expert overlap across candidate tokens.
- Start from ggml's existing expert-to-position mapping and group compatible operations using already-resolved routes.
- Apply each loaded expert tile to all its assigned verification positions while it is still in cache.
- Avoid unnecessary expert transfers.

#### 4. Adaptive speculation controller

- Choose a draft mechanism and depth from the current model's rollback support and measured proposal coverage, accepted prefix length, and drafting cost.
- Predict verification cost from shared weight reuse, observed expert locality, and rejected work.
- Use plain decoding when draft verification fails to improve the measured workload.

Correct speculative verification preserves the target sampling distribution. Validate that property and numerical behavior on the selected runtime. [Speculative decoding method](https://proceedings.mlr.press/v202/leviathan23a.html)

#### Validation gate

Measure:

$$
R=\frac{\text{Total emitted target tokens}}{\text{Total elapsed decode time}}
$$

Include drafting, verification, sampling, rollback or replay, synchronization, and I/O in elapsed time. Use per-stage times to explain the result. For overlapping work, elapsed wall-clock time determines the rate. Use the real Phase 1B traces to evaluate draft depth and byte-weighted expert overlap. Synthetic routing and acceptance sweeps can test sensitivity.

| Average output tokens per cycle | Maximum cycle time for 20 t/s | For 30 t/s |
| --- | --- | --- |
| 2 | 100 ms | 66.7 ms |
| 3 | 150 ms | 100 ms |
| 4 | 200 ms | 133.3 ms |
| 5 | 250 ms | 166.7 ms |

Require a measured reduction in time and traffic per emitted token against tuned upstream llama.cpp. If the measured costs leave no credible path to 20 tok/s, revisit the architecture before committing to production work. Report synthetic sensitivities as such.

### Phase 4 — CPU and optional accelerator execution

Objective: Establish which operations benefit from an available accelerator. Start with Iris Plus 655 on the NUC and measure each additional device and backend independently.

Test available, compatible backends:

- Native CPU execution.
- Vulkan.
- OpenVINO, if compatible.
- Hybrid CPU and iGPU execution.

Evaluate:

| Operation | Initial candidate |
| --- | --- |
| Single-token quantized multiplication | CPU |
| Batched verification | CPU or iGPU |
| Prompt processing | iGPU or CPU |
| MoE routing | CPU |
| Attention computation | Benchmark-dependent |

Build a cost-based execution planner rather than assigning operations permanently to a particular processor.

#### Validation gate

- Include dispatch, synchronization and data-copy overhead.
- Measure combined memory bandwidth consumption.
- Compare against optimized CPU-only execution.
- Retain iGPU acceleration only where it delivers measurable benefit.
- Test CPU-only fallback on both a machine with an available accelerator and a machine without one. Report device, driver, supported operations, and any added memory copies.

The iGPU must be treated as an optional accelerator, not additional independent memory bandwidth.

### Phase 5 — Adaptive RAM and SSD memory system

Objective: Support large models within available RAM without destabilizing the system.

Develop:

- Working-set budget calculation.
- Persistent residency for shared and frequently used weights.
- Bounded expert cache.
- Memory-mapped cold tensors.
- Asynchronous NVMe prefetch.
- Expert access-frequency tracking.
- Architecture-aware KV and recurrent-state budgeting.
- Dynamic batch and context-size controls.
- Memory-pressure detection.
- Derive resident and packed-weight budgets from the host's available memory and an optional user limit. Report the estimated working set at load time and offer a smaller batch or context when capacity is tight while preserving the selected weights.

#### Memory priority

| Memory tier | Priority |
| --- | --- |
| CPU cache / eDRAM | Small, frequently reused working sets |
| DDR4 RAM | Active weights, experts and execution state |
| NVMe SSD | Cold tensors and latency-sensitive model storage |
| SATA SSD | Model repository and less frequently accessed data |

CPU cache and eDRAM residency are primarily hardware-managed. ATE can influence locality but cannot treat them as freely allocatable VRAM.

Compare adaptive residency with llama.cpp's lazy loading and memory mapping. Track n-gram table reads separately from expert weight page-ins. [llama.cpp memory and lazy-loading options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

#### Validation gate

- Test representative memory budgets with a model that can fit at each size. Validate both file-backed loading and warm decode on the supported operating systems.
- Compare ordinary memory mapping with adaptive residency.
- Measure SSD bytes read per output token and cache hit rates.
- No sustained OS paging caused by memory pressure.
- Reserve adequate memory for the operating system.
- Avoid SSD streaming when weights can efficiently remain resident.

### Phase 6 — Thermal governor and sustained execution

Objective: Prevent short-lived performance gains from becoming long-term performance degradation.

Develop adaptive controls for:

- CPU thread count.
- Worker scheduling.
- Verification batch size.
- CPU/iGPU workload distribution.
- Memory pressure.
- Temperature trends.
- Sustained frequency.
- Inference cancellation and backpressure.

The controller should maximize sustained verified tokens/sec within measured hardware limits.

Use portable controls such as threads and batch size. Treat temperature, frequency, and power counters as capabilities of the host. When a metric is unavailable, rely on measured throughput and memory pressure, and report what the host exposes.

#### Validation gate

- Continuous 60-minute workload.
- No sustained thermal throttling.
- No operating-system freezing or uncontrolled memory usage.
- Performance during the final 15 minutes within 10% of stabilized initial performance.
- System responsiveness measured using a repeatable background workload.
- No unsafe modification of hardware thermal or power protections.

Normal power-limit behavior must be distinguished from actual thermal throttling.

### Phase 7 — Research and release readiness

Review Phase 1B and subsequent GPT-OSS runs to choose which cache-aware layouts, batch widths, and draft modes to keep. Use measured verifier cost, accepted output, quality, and tail latency to decide what generalizes. Assess the remaining gap to 20 and 30 tok/s using the separate pinned Qwen4 run and its own execution profile.

Assess the public preview on portability, reliability, reproducibility, and a useful real-model improvement over tuned upstream llama.cpp. A smaller measured gain can justify a preview while the NUC research continues. Publish the configurations where adaptive execution helps, where baseline is preferable, and which combinations still need testing.

### Phase 8 — Cross-platform validation and NUC target run

Reproduce the best GPT-OSS configuration as the primary development and regression benchmark. Exercise the release configurations across CPU and model families. Run the pinned Qwen4 checkpoint as a separate research benchmark. Use each model's own weights, tuned upstream baseline, and matching settings for baseline versus adaptive tests.

#### Evaluation order

| Priority | Model | Purpose |
| --- | --- | --- |
| 1 | GPT-OSS 20B, pinned Ollama GGUF | Primary regression benchmark for cache-aware execution and verification width |
| 2 | Qwen4-35B-A3B, Unsloth `UD-Q4_K_M` | Test the separate 20 tok/s feasibility research target, quality, and sustained stability |
| 3 | Gemma 4 26B-A4B | Validate different attention and routing behavior |
| 4 | Smaller dense model | Portable build, fallback, API, and shared tensor-path validation |
| 5 | Large dense model | Compatibility and physical-limit assessment |

Compare each model against tuned upstream llama.cpp. Reuse the strongest verified GPT-OSS configuration from Phase 1B for its comparisons. Establish a filled 4K CPU-only Qwen4 baseline before evaluating its prompt lookup, native MTP, and compatible DFlash2 options. Profile Qwen4's Q8_0 projections, output head, residual mixers, experts, and recurrent state to identify where the GPT-OSS findings transfer. [SPEED-Bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/bench/speed-bench/README.md) · [Qwen4 DFlash2 support](https://github.com/ggml-org/llama.cpp/pull/33695)

#### Benchmark requirements

- Identical model weights and quantization.
- Identical context and sampling configuration.
- Real coding, reasoning and conversation workloads.
- Filled context depths of 2K, 4K, 8K, and 16K. Report throughput at each depth.
- Cold and warm prompt processing.
- Decode throughput and time to first token.
- Speculative acceptance rate.
- Actual expert overlap.
- Power and temperature where available, plus memory consumption.
- Functional code correctness and reasoning quality.
- Reproducible reports with CPU and OS, model and quant identifiers, runtime revision, execution mode, effective thread and batch settings, and prefill and decode metrics for both modes.
- Full-model smoke tests for the documented Intel, AMD, and ARM64 coverage. Force the baseline path and verify graceful fallback for unavailable CPU features and unsupported operation combinations. Publish only tested combinations as validated.

#### NUC research criteria

| Metric | Proposed acceptance target |
| --- | --- |
| Qwen4 generation throughput | First test sustained 20 tok/s on copy-heavy edits, single-request Qwen4 `UD-Q4_K_M` |
| Higher throughput | Reopen 30 tok/s only after the 20 tok/s quality and stability checks pass |
| Consistency | 90% of tested coding prompts achieve at least 20 t/s |
| Cross-model research goal | At least two large MoE families reach 20 tok/s on documented hardware configurations |
| Cold 2K-token prompt TTFT | Within 60 seconds |
| Time to first token after a cached prompt with 256 new input tokens | Within 5 seconds |
| Sustained stability | 60 minutes |
| Output quality | No material regression against the same baseline model |

These are acceptance targets. Report measured results with their runtime configuration and context depth.

Rejected draft tokens, cached prompt tokens and aggregate concurrent-request throughput must not be counted as generated output throughput.

### Phase 9 — Public CLI, API, and release

Ship the first preview as a CLI and local inference API alongside the benchmark harness. Keep the dashboard as a later interface milestone.

#### CLI requirements

```text
ate hardware profile
ate benchmark tensors
ate benchmark memory
ate benchmark speculation
ate model inspect
ate model load
ate run --mode baseline
ate run --mode adaptive
ate monitor
ate serve --mode adaptive
ate report export
```

These are planned command shapes. Document model file input, prompt and context settings, thread and memory limits, and how to run the same workload in both modes. Report the detected CPU and backend, selected mode and kernel coverage, and any fallback that affects the result.

#### API requirements

- OpenAI-compatible local inference API.
- Streaming responses.
- Model selection.
- Context configuration.
- Cancellation.
- Resource-budget controls.
- Live performance telemetry.

#### Open-source release requirements

- Publish ATE's source, reproducible build instructions, versioned releases for validated platform targets, and a short start-to-finish example using a supported model. Provide a source-build path for the other documented targets.
- Document an open-source license for ATE before publishing, pin and credit upstream components, and retain their license notices. Distribute the engine and benchmark tools, with separate instructions for obtaining model weights from their publishers. [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) · [ggml license](https://github.com/ggml-org/ggml/blob/master/LICENSE)
- Include contribution instructions for CPU kernels and model adapters, a compatibility matrix, benchmark prompts and settings, and machine-readable result exports. Run build, numerical parity, dispatch and fallback tests in CI, with full-model hardware measurements published as separate benchmark results.
- Validate the public package with a fresh install, model load, generation, and a baseline/adaptive benchmark on representative Intel, AMD, and ARM64 hosts. A smaller dense checkpoint can cover setup on limited-RAM hosts. Publish at least one repeatable full-model improvement with matched quality, and document results where users should choose baseline mode.

#### User interface

##### ATE Performance Dashboard

**Concept**

Illustrative interface using hypothetical data

| Metric | Example | Detail |
| --- | --- | --- |
| Generation speed | 26.4 t/s | Current model and hardware profile |
| Draft acceptance | 81% | Adaptive verification |
| CPU utilization | 72% |  |
| iGPU utilization | 35% |  |
| RAM usage | 22.7 / 32 GB |  |
| RAM bandwidth | 27.8 GB/s |  |
| CPU temperature | 68°C |  |

##### Execution modes

- Balanced
- Maximum throughput
- Low power
- Low memory

The production dashboard must display measured telemetry rather than estimated or simulated values.

## 5. Non-negotiable engineering rules

Claude should evaluate whether the following constraints are properly enforced:
1. Never assume software can increase physical memory bandwidth.
2. Never treat RAM as an independent GPU compute device.
3. Never assume SSD streaming improves generation speed.
4. Never alter expert routing solely to increase throughput.
5. Never sacrifice model quality silently.
6. Never claim speculative tokens as verified outputs.
7. Never assume CPU and iGPU acceleration is additive.
8. Never optimize peak speed at the expense of sustained performance.
9. Never rebuild existing optimized infrastructure without evidence.
10. Never declare success based exclusively on synthetic benchmarks.
11. Keep baseline execution available and report fallback behavior when an optimization is unsupported or unsuitable for the current configuration.
12. Scope compatibility and speed claims to the verified CPU, runtime, model, quantization, and workload.

## 6. Independent review

Audit the GPT-OSS verification-width results, cache-aware execution, output parity, and portability across CPU and model families. Compare with the upstream weight layout, grouped expert execution, and rollback paths. Review the pinned Qwen4 weight inventory and 20 tok/s feasibility budget separately with the same model, quantization, quality requirement, and single-request configuration on the NUC.

For each finding, label the claim **MEASURED**, **CALCULATED**, or **GUESSED**, show the arithmetic or source, explain its effect on the NUC targets or public compatibility, and give a falsifiable experiment. Distinguish logical model bytes, physical DRAM traffic, and storage traffic.
