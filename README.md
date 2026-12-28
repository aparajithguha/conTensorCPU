# conTensorCPU

### Big AI models on the small PC you already own. No graphics card.

A 20-billion-parameter model, writing at **up to about 10 tokens a second** in 4-bit mode on a mini PC with a
4-core laptop processor from 2018, and about 8 with the chat's default settings. conTensorCPU gets more out of that processor and its memory: it changes **how the model is read and
computed**, not the model.

- **Keep your model.** No converting, no retraining.
- **Keep your data.** Everything runs on your own machine.
- **Keep your hardware.** An AVX2 processor and enough memory for the model.
- **Free and open.** MIT licence, built on [llama.cpp](https://github.com/ggml-org/llama.cpp).

## The numbers

Measured with gpt-oss 20B on an Intel NUC8i5 (i5-8259U, 32 GB DDR4-2133, Windows).

### Pick your speed

| Mode | Speed (10-task average) | Same next word as full precision |
|---|---|---|
| Full precision (default) | 7.7 tokens/s | 99.6% on a repeat run |
| 8-bit (optional) | 8.8 tokens/s, +13% | 99.0% |
| 4-bit (optional) | **9.5 tokens/s, +23%** (typical task about 10) | 94.3% |

8-bit and 4-bit shrink only the numbers used to look back over the chat, in memory. Your model file is not changed.
They do change some answers, so they are off unless you switch them on (`ATE_ATTN_BITS=8` or `4`). In this test all
three modes got 3 of 4 code edits exactly right. It used 8 threads and no read-ahead, not the chat's settings.

### What single speed-ups do

| | Before | With conTensorCPU |
|---|---|---|
| **Long chats** (writing speed with 4,096 words of history) | 4.76 tokens/s | **6.26 tokens/s, +32%** |
| **Long prompts** (reading a 2,048-word prompt) | 22.5 words/s | **31.1 words/s, about 1.4 times** |

Each row is an earlier test of one speed-up on its own, so these speeds are lower than the ones above. The long-chat
one makes no real difference to a fresh, empty chat. With the chat's default settings it wrote 8.2 to 8.4 tokens a
second. How each test was run: [docs/PHASE2.md](docs/PHASE2.md).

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
- The 8-bit and 4-bit modes were tested on only ten tasks. Longer chats and harder reasoning are not measured.
- Qwen and Gemma support is the newest change and only part of the test set has been run on it. No speed has been
  measured for them.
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
