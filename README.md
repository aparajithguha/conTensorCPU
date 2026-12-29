# conTensorCPU

### Big AI models on the small PC you already own. No graphics card.

**llama.cpp alone: 4.7 tokens a second. With conTensorCPU: 7.9.** Same PC, same model, same ten tasks deep in a long chat: **70% more**.
An optional 4-bit mode reaches about 9.5. The PC is a mini PC with a 4-core laptop processor from 2018.

- **Keep your model.** No converting, no retraining.
- **Keep your data.** Everything runs on your own machine.
- **Keep your hardware.** An AVX2 processor and enough memory for the model.
- **Free and open.** MIT licence, built on [llama.cpp](https://github.com/ggml-org/llama.cpp).

All numbers below: gpt-oss 20B on an Intel NUC8i5 (i5-8259U, 32 GB DDR4-2133, Windows).

## From llama.cpp to conTensorCPU, step by step

One test run, 8 threads, 4,096 words of chat history, timing one word at a time. Each row adds one thing to the row
above it.

| Step | What was added | Time per word | Tokens a second | Gain over llama.cpp | |
|---|---|---|---|---|---|
| 0 | **llama.cpp alone** | 218 ms | 4.6 | | `█████████` |
| 1 | Faster math for long chat history | 179 ms | 5.6 | +22% | `███████████` |
| 2 | Weight tables packed into fewer bytes | 152 ms | 6.6 | +44% | `█████████████` |
| 3 | Word-list shortcut | 136 ms | **7.4** | **+60%** | `███████████████` |

The same run then wrote real answers to ten tasks (code edits, new code, reasoning, chat):

| | Tokens a second | Exact code edits |
|---|---|---|
| llama.cpp alone, 8 threads | 4.7 | 3 of 4 |
| Steps 1 and 2, 4 threads | 7.0 | 3 of 4 |
| Steps 1 to 3, 4 threads | **7.9, +70%** | 3 of 4 |

Four answers were word for word the same as llama.cpp's. The other six were worded differently and read as the same
quality.

The gain is largest deep in a long chat. In an empty chat llama.cpp alone is already faster, about 6.4 tokens a second
(llama-bench), so there is less to win there.

## Going further: optional modes

A later test with the same ten tasks and shorter history, so compare these rows with each other, not with the tables
above.

| Mode | Tokens a second | Gain | Same next word as full precision |
|---|---|---|---|
| Full precision (default) | 7.7 | | 99.6% on a repeat run |
| 8-bit | 8.8 | +13% | 99.0% |
| 4-bit | **9.5** (typical task about 10) | **+23%** | 94.3% |

8-bit and 4-bit shrink, in memory, only the numbers used to look back over the chat. They change some answers, so they
are off unless you switch them on (`ATE_ATTN_BITS=8` or `4`).

## Every experiment, including the ones that failed

Each row is its own test, comparing the engine without and with that one change.

| Experiment | What was timed | Without | With | Result | In the chat |
|---|---|---|---|---|---|
| Math for long chat history | writing, 4,096 words of history | 4.76 | 6.26 tokens/s | +32% | On |
| Packed weight tables | writing, long chat | 6.21 | 6.97 tokens/s | +12% | On |
| Word-list shortcut | writing, long chat | 7.12 | 8.23 tokens/s | +16% | On |
| Experts take several words at once | reading a 2,048-word prompt | 22.5 | 31.1 words/s | +39% | On |
| Read-ahead, with 4 threads instead of 8 | writing, 1,024-word prompt | 9.14 | 9.63 tokens/s | +5% | On |
| 8-bit history numbers | ten tasks | 7.73 | 8.77 tokens/s | +13%, changes some answers | Optional |
| 4-bit history numbers | ten tasks | 7.73 | 9.52 tokens/s | +23%, changes more answers | Optional |
| English and code words only | writing, long chat | 8.23 | 8.37 tokens/s | Small; cannot write other scripts | Optional |
| New math for the large weight tables | writing | 6.82 | 6.73 tokens/s | No gain: memory is the limit | Off |
| Guessing words ahead | chat | 5.81 | 5.80 tokens/s | No guesses were made in that run | Off |
| Using the built-in graphics chip | reading a 2,048-word prompt | 26.0 | 14.3 words/s | Slower | Not used |

With the chat's default settings it wrote 8.2 to 8.4 tokens a second. How each test was run:
[docs/PHASE2.md](docs/PHASE2.md) and [docs/PHASE1B.md](docs/PHASE1B.md).

## How it works

A model writes one word at a time. conTensorCPU saves time at each step of that work.

```mermaid
flowchart TD
    M[("Your model file<br/>unchanged")] --> R["Read it smarter<br/><b>some tables in fewer bytes, fetched early</b>"]
    Q["Your question"] --> A
    R --> A["1. Look back over the chat<br/><b>faster math for long history</b>"]
    A --> B["2. Ask a few experts inside the model<br/><b>several words at once while reading (gpt-oss)</b>"]
    B --> C["3. Score every word it knows<br/><b>quick rough pass, then the best 4,000 in full</b>"]
    C --> W["Next word"]
    W -- "repeat" --> A
```

## Models

| Model | Where it stands |
|---|---|
| **gpt-oss 20B** | Running on real hardware |
| **Qwen 3.6 35B** | Early support, tried only on a small stand-in model |
| **Gemma 4 26B** | Early support, tried only on a small stand-in model |

## Coming next: inside your own Ollama

Use it from Ollama's chat window, `ollama run` and the API you already use. It is built and waiting for its first
Windows test; it will appear here after that.

## Try it today (Windows)

Build on a Mac with the mingw-w64 cross-compiler, cmake, zip and git:

```bash
sh scripts/fetch_llama.sh --ui
```

```bash
sh scripts/build_llama_win.sh
```

Copy `dist/ate-chat.zip` to your PC, unzip it and double-click `start-chat.bat`. Then open
http://127.0.0.1:8080 and chat.

It looks for the gpt-oss 20B file that Ollama downloads; to use another model, drag its `.gguf` file onto
`start-chat.bat`. `ate-report.zip` tells you which speed-ups fit each model you have. The server also offers an
OpenAI-style API at the same address (not tested here).

## Good to know

This is an early project, tested on one PC.

- One speed-up scores unlikely words only roughly. Switch it off with `ATE_SHORTCUT=0`.
- These are tests on one PC, mostly with ten tasks or fewer. Longer chats and harder reasoning are not measured.
- Qwen and Gemma support is the newest change. It has passed the tests on small stand-in models only, and no speed
  has been measured for them.
- There is no ready-made download yet.

<details>
<summary><b>Switches</b></summary>

Set these before starting the chat.

| Switch | In `start-chat.bat` | Meaning |
|---|---|---|
| `ATE_SHORTCUT=0` | on | Score every word in full. |
| `ATE_THREADS` | 4 | Threads used for writing. |
| `ATE_AHEAD=0` | on | No read-ahead. |
| `ATE_MOE_BATCH=0` | on | Experts take one word at a time. |
| `ATE_ENGLISH=1` | off | Skip words in other scripts. |
| `ATE_ATTN_BITS=4` | off | Faster, but changes answers (`start-chat-4bit.bat`). |
| `ATE_SHORTCUT_BITS=1` | off | Experimental rougher first score. Not accurate enough so far. |

</details>

<details>
<summary><b>Testing and measuring tools</b></summary>

The tests compare the patched engine with itself on small random models. They need an AVX2 machine, or Apple
silicon with Rosetta, plus cmake and Python with numpy.

```bash
sh scripts/fetch_llama.sh
```

```bash
sh tests/llama/run.sh
```

The repository also has the hardware profiler and math checks the work started from (C++20):

```bash
sh scripts/fetch_ggml.sh
```

```bash
cmake -S . -B build && cmake --build build -j8 && ctest --test-dir build --output-on-failure
```

See [docs/PHASE0.md](docs/PHASE0.md) and [docs/PHASE1.md](docs/PHASE1.md).

</details>

## Credits and licence

MIT, see [LICENSE](LICENSE). The patch changes llama.cpp, which is also MIT; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The idea of an optional 1-bit first score for the word list
comes from llama.cpp [pull request 34304](https://github.com/ggml-org/llama.cpp/pull/34304).
