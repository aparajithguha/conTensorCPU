# Phase 0: hardware profiler and benchmarks

Status on 2026-12-23: **built and tested on macOS (M1) and run on the NUC.** The Windows
program was built on the Mac with mingw-w64 (GCC 16.2). Microsoft's compiler is untried.
No model weights are downloaded or loaded.

## NUC results (`reports/nuc-profile.json`, one run)

| Item | Measured |
|---|---|
| Processor | i5-8259U, 4 cores, 8 threads, AVX2 |
| RAM | 2 x 16 GB, one per channel, running at 2133 (rated 2400); peak 34.1 GB/s |
| RAM read / write | 25.3 / 28.8 GB/s best |
| 4-bit weight probe | 27.0 GB/s at 8 threads; 24.7 at 4; 8.3 at 1 |
| Sustained, 2 minutes | 27.4 to 26.3 GB/s while the clock fell from 3.6 to 3.05 GHz |
| Multiply-add | 452 GFLOP/s from 4 threads |
| int8 dot in cache | 158 GMAC/s at 4 threads, 129 at 8 |
| NVMe (CT1000P1SSD8, holds C: and D:) | about 1.7 GB/s sequential read; 4 KiB random read 72 us median |
| F: (TOSHIBA MQ01ABD100) | 5400 rpm hard disk, not tested |
| Integrated GPU | Iris Plus 655, OpenCL 2.1 and Vulkan 1.2, driver 27.20.100.8681 |

Reading the results:

- Weight reading is limited by memory from about 4 threads. The processor can do about
  three times more int8 arithmetic than memory can feed.
- The plain read test (25.3) came out below the weight probe (27.0), so it understates
  the ceiling. Cause not yet known.
- The GPU figures (212 GFLOP/s, 5.1 GB/s read) are not trusted: the read test uses a
  scattered access pattern that suits Intel graphics badly.
- C: wrote at 121 MB/s against 1787 MB/s on the other partition of the same drive,
  probably the drive's write cache filling. Reads matched.

## Run it on the NUC (ready-made program, nothing to install)

1. Copy `ate-nuc-ready.zip` to the NUC and extract it, for example to `C:\ate`.
2. Close browsers and other heavy programs and keep the NUC plugged in.
3. In PowerShell:

```powershell
cd C:\ate
.\scripts\run_phase0.bat D:\
```

`D:\` is the SATA SSD; change the letter if yours differs, or leave it out to test
only the drive holding the folder. It first tests the program itself and stops if
that fails. The profile takes about 5 to 10 minutes. It creates a 4 GB temporary
file on each tested drive and deletes it.

Send back `reports\nuc-profile.json`. If something fails or crashes, send the screen
text too; results from finished stages are already in that file. It holds hardware
details, drive models, folder paths you chose, and measurements. It holds no serial
numbers and no computer or user name, unless a folder path you chose contains one.

The programs are not signed, so Windows may warn before running them.

## Building it yourself instead

With Microsoft's compiler on the NUC, from the `ate-phase0.zip` source:

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.CMake.Project --includeRecommended"
```

```powershell
.\scripts\build_windows.bat
```

Or from the Mac with mingw-w64 (`brew install mingw-w64`), which is how the ready-made
program was made:

```bash
cmake -S . -B build/win -DCMAKE_TOOLCHAIN_FILE=cmake/mingw-w64.cmake
cmake --build build/win -j8
```

Each report records which compiler built the program. Speeds can differ somewhat
between the two compilers.

## Commands

| Command | What it does |
|---|---|
| `ate hardware scan` | Detects processor, memory sticks, graphics, drives |
| `ate hardware profile` | Scan, all benchmarks, sustained test, saved report |
| `ate benchmark cpu` | Multiply-add, int8 dot, 4-bit probe from RAM, by thread count |
| `ate benchmark memory` | Read, write, copy, triad, latency by working-set size |
| `ate benchmark storage --dir D` | Sequential and random reads and writes |
| `ate benchmark gpu` | Integrated GPU through OpenCL |
| `ate report FILE...` | Summary of saved reports (text, JSON or CSV) |

`ate --help` lists the options and exit codes.

## Reading the numbers

- **None of them is a token-per-second figure.**
- `q4_probe_from_ram` is how fast 4-bit weights can be read and multiplied. It is a
  simplified probe, not ggml's Q4_K, which also applies per-block scales.
- GB/s means 10^9 bytes per second. Copy and triad count bytes read plus written.
- Sizes are binary (MiB, GiB).

## Exit criteria

| Criterion from the plan | macOS | Windows / NUC |
|---|---|---|
| Builds | Pass | Pass with mingw-w64; Microsoft's compiler not tried |
| Hardware detected accurately | Pass (scan matches this Mac) | Pass: processor and RAM match what Windows reported earlier |
| Unsupported GPU capability reported | Partly: absent Vulkan is reported; no machine without OpenCL was tried | Not tried |
| Valid structured results | Pass | Pass |
| Sustained RAM and SSD performance | RAM: 30 s run. SSD: only a 512 MB file, which may sit in the drive's cache | RAM: 2 min. SSD: 4 GiB file |
| Reproducible | Medians of two full runs differed by up to about 12%; single samples were as much as 40% low | One run; samples mostly within a few percent |
| Non-destructive storage test | Pass, including after Ctrl+C | Ran to completion |
| No model weights | Pass | Pass (no download code exists) |

**Exit gate: report produced.** Moving to Phase 1 waits for the owner's approval.

## Known limits

- Median and p95 latency are recorded for storage reads only. Other tests record
  median, minimum and maximum over the repeats.
- Memory use is recorded as each test's buffer size, not the program's peak.
- Closing the console window in the middle of a storage test can leave
  `ate-storage-test-*.bin` behind; delete it by hand. Ctrl+C cleans up.
- CPU temperature and package power are reported as unavailable; Windows needs a
  vendor driver for them. Sustained behaviour is judged from throughput over time
  and, on Windows, effective clock speed.
- The channel mode of RAM is not reported by the OS. It is judged from the number
  of sticks and measured bandwidth.
- Vulkan is detected but not benchmarked until Phase 3.
- Storage random reads are measured at 1 and 8 threads, one request per thread.
  Asynchronous streaming is Phase 4.
- The Intel (AVX2) kernels were checked for correctness on the Mac through Rosetta.
  Speeds measured that way mean nothing for the NUC.
- The plan lists CLI11; this uses a small parser of its own, so the build needs no
  third-party code. ggml is added in Phase 1.

## Build on the Mac

```bash
cmake -S . -B build
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

`reports/mac-m1-profile.json` is the development-machine run. It is not evidence
about the NUC.
