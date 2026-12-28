# conTensorCPU

Speed-ups for running large mixture-of-experts models on the processor of a small PC, with no graphics card.
Built as a patch on [llama.cpp](https://github.com/ggml-org/llama.cpp).

**Status: early.** Measured on one PC (Intel NUC8i5, i5-8259U, 32 GB DDR4-2133, Windows) with gpt-oss 20B.
There is no ready-made download yet.

## What it does

The model file is not converted. The engine changes how the processor reads it:

- **Chat-history reading:** faster math for looking back over long conversations.
- **Packing:** some weight tables are read from memory in fewer bytes, with the same numbers.
- **Word-list shortcut:** every word gets a rough score first, and only the best 4,000 are scored in full.
- **Grouped expert math:** experts take several words at once while a prompt is read (gpt-oss only).
- **Read-ahead:** asks memory for data early.

## Measured so far (gpt-oss 20B on the NUC)

| What was measured | Before | After |
|---|---|---|
| Writing speed with 4,096 words of history (llama-bench, long-history change only) | 4.76 tokens/s | 6.26 tokens/s |
| Reading a 2,048-word prompt (grouped expert math only, same top word at 256 of 256 places) | 22.5 words/s | 31.1 words/s |
| Writing speed with an empty history (long-history change only) | 6.43 tokens/s | 6.48 tokens/s (no real change) |

In the chat, with its default settings, it wrote about 8.2 to 8.4 tokens/s. Details and limits of each test are in
[docs/PHASE2.md](docs/PHASE2.md).

Not everything gives identical scores. The word-list shortcut scores less likely words only roughly. An optional
4-bit attention mode (off by default) was 23% faster in a 10-task test but picked a different next word more often.

## Which models

| Model | State |
|---|---|
| gpt-oss 20B | Run on real weights on the NUC. |
| Qwen 3.6 35B (mixture of experts) | Some speed-ups switch on. Checked only on a small random stand-in model. |
| Gemma 4 26B (mixture of experts) | Some speed-ups switch on. Checked only on a small random stand-in model. |

No speed has been measured for Qwen or Gemma. Their support is the newest change and only part of the test set
has been run on it.

## How to use it (Windows)

The programs are built from source. The build has been done on a Mac, using the mingw-w64 cross-compiler, cmake,
zip and git.

```bash
sh scripts/fetch_llama.sh --ui
```

```bash
sh scripts/build_llama_win.sh
```

Then copy `dist/ate-chat.zip` to the Windows PC, unzip it, and double-click `start-chat.bat`. Open
http://127.0.0.1:8080 in a browser to chat. The server is llama.cpp's, so it also offers an OpenAI-style API at
the same address (not tested here).

`start-chat.bat` looks for the gpt-oss 20B file that Ollama downloads. To use another model, drag its `.gguf`
file onto `start-chat.bat`. The PC needs a processor with AVX2 and enough memory to hold the model.

`ate-report.zip` tells you which speed-ups apply to each model you already have, without loading it.

### Switches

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

## Ollama

A version that runs inside your own Ollama (chat window, `ollama run` and API) is built and waiting for its first
Windows test. It is not in this repository yet; it will be added after that test.

## Testing

The tests compare the patched engine with itself on small random models. They need an AVX2 machine, or Apple
silicon with Rosetta, plus cmake and Python with numpy.

```bash
sh scripts/fetch_llama.sh
```

```bash
sh tests/llama/run.sh
```

## Measuring tools

The repository also has the hardware profiler and math checks the work started from (C++20):

```bash
sh scripts/fetch_ggml.sh
```

```bash
cmake -S . -B build && cmake --build build -j8 && ctest --test-dir build --output-on-failure
```

See [docs/PHASE0.md](docs/PHASE0.md) and [docs/PHASE1.md](docs/PHASE1.md).

## Credits and licence

MIT, see [LICENSE](LICENSE). The patch changes llama.cpp, which is also MIT; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The idea of an optional 1-bit first score for the word list
comes from llama.cpp [pull request 34304](https://github.com/ggml-org/llama.cpp/pull/34304).
