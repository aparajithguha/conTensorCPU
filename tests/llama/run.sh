#!/bin/sh
# Checks the patched llama.cpp against itself with ATE_ATTN on and off, on a tiny random model.
# Needs an AVX2 x86-64 machine, or Apple silicon with Rosetta; cmake, python3 with numpy.
#   sh scripts/fetch_llama.sh && sh tests/llama/run.sh
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DIR=${LLAMA_DIR:-$ROOT/third_party/llama.cpp}
BUILD=${BUILD_DIR:-$ROOT/build/llama-test}
ARCH=""
EXTRA=""
if [ "$(uname -s)" = Darwin ]; then
  ARCH="-arch x86_64"
  EXTRA="-DCMAKE_OSX_ARCHITECTURES=x86_64 -DCMAKE_SYSTEM_PROCESSOR=x86_64 -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF"
  export ROSETTA_ADVERTISE_AVX=1
fi
cmake -S "$DIR" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF $EXTRA \
  -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF > /dev/null
cmake --build "$BUILD" --target llama -j 8 > "$BUILD/build.log" 2>&1 || { tail -20 "$BUILD/build.log"; exit 1; }
LIBS="$BUILD/src/libllama.a $BUILD/ggml/src/libggml.a $BUILD/ggml/src/libggml-cpu.a $BUILD/ggml/src/libggml-base.a"
[ "$(uname -s)" = Darwin ] || LIBS="$LIBS -lpthread -ldl -lm"
${CXX:-c++} $ARCH -O2 -std=c++17 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" "$ROOT/tests/llama/e2e.cpp" $LIBS -o "$BUILD/e2e"
python3 "$ROOT/tests/llama/tiny_model.py" "$BUILD/tiny.gguf"
cd "$BUILD"
for n in 1 4 8; do
  ATE_ATTN=1 ./e2e tiny.gguf new.bin $n > new.out 2> new.log || { cat new.out; echo "new code failed, $n threads"; exit 1; }
  ATE_ATTN=0 ./e2e tiny.gguf old.bin $n > old.out 2> old.log || { cat old.out; echo "original code failed, $n threads"; exit 1; }
  # A silent fall-back to the original code would make the comparison meaningless.
  grep -q "ATE: grouped attention active" new.log && grep -q "ATE: several-token attention active" new.log &&
    ! grep -q "ATE:" old.log || { echo "the new code did not switch on and off as expected"; exit 1; }
  printf '%s threads: ' $n
  python3 "$ROOT/tests/llama/compare.py" old.bin new.bin
  sed 's/^/  new code,      /' new.out
  sed 's/^/  original code, /' old.out
done
# the faster math for BF16 weights: compared with exact arithmetic on the same values
python3 "$ROOT/tests/llama/tiny_model.py" tiny-bf16.gguf bf16
python3 "$ROOT/tests/llama/tiny_model.py" tiny-ref.gguf bf16-as-f32
for n in 1 4 8; do
  ATE_GEMV=0 ./e2e tiny-ref.gguf ref.bin $n > ref.out 2> ref.log || { cat ref.out; echo "reference failed, $n threads"; exit 1; }
  ATE_GEMV=1 ./e2e tiny-bf16.gguf new.bin $n > new.out 2> new.log || { cat new.out; echo "new math failed, $n threads"; exit 1; }
  # exit 9 is allowed here: with BF16 weights the original code itself scores a batch differently from
  # one token at a time (0.16 against a limit of 0.02), because it rounds the input vector
  ATE_GEMV=0 ./e2e tiny-bf16.gguf old.bin $n > old.out 2> old.log || [ $? -eq 9 ] || { cat old.out; echo "original math failed, $n threads"; exit 1; }
  grep -q "ATE: tensor engine active" new.log && ! grep -q "tensor engine" old.log || { echo "the tensor engine did not switch on and off"; exit 1; }
  printf '%s threads, BF16 weights: ' $n
  python3 "$ROOT/tests/llama/compare_bf16.py" ref.bin new.bin old.bin
  sed 's/^/  new math,      /' new.out
  ATE_PACK=1 ./e2e tiny-bf16.gguf pack.bin $n > pack.out 2> pack.log || { cat pack.out; echo "packed weights failed, $n threads"; exit 1; }
  grep -q "ATE: packed weights active" pack.log || { echo "the packed weights did not switch on"; exit 1; }
  printf '%s threads, packed weights: ' $n
  python3 "$ROOT/tests/llama/compare_bf16.py" ref.bin pack.bin old.bin
  sed 's/^/  packed,        /' pack.out
done
# read-ahead (ATE_AHEAD) only asks for data early: every score must be the same to the last bit
python3 "$ROOT/tests/llama/tiny_model.py" tiny-gptoss.gguf bf16-mxfp4
for n in 1 4 8; do
  for a in 0 4096; do
    ATE_ATTN=1 ATE_PACK=1 ATE_SHORTCUT=1 ATE_SHORTCUT_BEST=64 ATE_AHEAD=$a ./e2e tiny-gptoss.gguf ahead$a.bin $n > ahead$a.out 2> ahead$a.log || [ $? -eq 9 ] || { cat ahead$a.out; echo "read-ahead $a failed, $n threads"; exit 1; }
    for said in "ATE: packed weights active" "ATE: word shortcut active"; do
      grep -q "$said" ahead$a.log || { echo "not running with read-ahead $a: $said"; exit 1; }
    done
  done
  cmp -s ahead0.bin ahead4096.bin || { echo "read-ahead changed the scores, $n threads"; exit 1; }
  echo "$n threads, read-ahead: scores identical to the last bit"
done

# experts in 4 bits, several rows at a time (prompt reading and guess checking): same scores as one row at a time
python3 "$ROOT/tests/llama/tiny_model.py" tiny-moe.gguf mxfp4
for n in 1 4 8; do
  # exit 9 is allowed for both: on this random 4-bit model the unchanged engine already scores a batch
  # differently from one token at a time. The switch must not change anything, that number included.
  ATE_ATTN=1 ATE_GEMV=1 ATE_MOE_BATCH=0 ./e2e tiny-moe.gguf old.bin $n > old.out 2> old.log || [ $? -eq 9 ] || { cat old.out; echo "one row at a time failed, $n threads"; exit 1; }
  ATE_ATTN=1 ATE_GEMV=1 ATE_MOE_BATCH=1 ./e2e tiny-moe.gguf new.bin $n > new.out 2> new.log || [ $? -eq 9 ] || { cat new.out; echo "grouped experts failed, $n threads"; exit 1; }
  grep -q "ATE: grouped expert math active" new.log && ! grep -q "grouped expert math" old.log || { echo "the grouped expert math did not switch on and off"; exit 1; }
  cmp -s old.out new.out || { echo "guess checking differs with grouped experts, $n threads"; exit 1; }
  printf '%s threads, grouped experts: ' $n
  python3 "$ROOT/tests/llama/compare.py" old.bin new.bin
  sed 's/^/  grouped,       /' new.out
done
# English and code only: words of other scripts are left out, every other score stays
python3 "$ROOT/tests/llama/tiny_model.py" tiny-words.gguf bf16 keep.bin
for n in 1 4 8; do
  for kind in ATE_PACK ATE_GEMV; do
    env $kind=1 ./e2e tiny-words.gguf plain.bin $n > plain.out 2> plain.log || { cat plain.out; echo "$kind failed, $n threads"; exit 1; }
    env $kind=1 ATE_ENGLISH=1 ./e2e tiny-words.gguf eng.bin $n > eng.out 2> eng.log || { cat eng.out; echo "switch failed, $n threads"; exit 1; }
    grep -q "ATE: word skipping active" eng.log && ! grep -q "word skipping" plain.log || { echo "word skipping did not switch on and off"; exit 1; }
    printf '%s threads, %s + English only: ' $n $kind
    python3 "$ROOT/tests/llama/compare_english.py" keep.bin plain.bin eng.bin
    sed 's/^/  English only,  /' eng.out
  done
  # The switch on its own: the other BF16 math is llama.cpp's, which scores a batch differently from one
  # token at a time (exit 9, as above), so that exit is accepted here.
  ./e2e tiny-words.gguf plain.bin $n > plain.out 2> plain.log || [ $? -eq 9 ] || { cat plain.out; echo "original code failed, $n threads"; exit 1; }
  ATE_ENGLISH=1 ./e2e tiny-words.gguf eng.bin $n > eng.out 2> eng.log || [ $? -eq 9 ] || { cat eng.out; echo "switch alone failed, $n threads"; exit 1; }
  grep -q "ATE: word skipping active" eng.log || { echo "word skipping did not switch on"; exit 1; }
  printf '%s threads, English only by itself: ' $n
  python3 "$ROOT/tests/llama/compare_english.py" keep.bin plain.bin eng.bin
done
# the word shortcut: the best words scored in full, alone and with English only
for n in 1 4 8; do
  for kind in ATE_PACK ATE_GEMV ATE_NONE; do
    # Alone (ATE_NONE) everything but the listed rows is llama.cpp's own math, so that is what to compare
    # with; it rounds the table's input to BF16, so listed rows agree less closely than with the other two.
    # llama.cpp's single words and batches differ there (exit 9, as above).
    exact=1e-4; [ $kind = ATE_NONE ] && exact=0.02
    env $kind=1 ./e2e tiny-words.gguf plain.bin $n > plain.out 2> plain.log || [ $? -eq 9 ] || { cat plain.out; echo "$kind failed, $n threads"; exit 1; }
    for english in 0 1; do
      # single words and batches now round differently, so e2e's own comparison of the two may fail (exit 9)
      env $kind=1 ATE_SHORTCUT=1 ATE_SHORTCUT_BEST=64 ATE_ENGLISH=$english ./e2e tiny-words.gguf short.bin $n > short.out 2> short.log || [ $? -eq 9 ] || { cat short.out; echo "shortcut failed, $n threads"; exit 1; }
      grep -q "ATE: word shortcut active" short.log || { echo "word shortcut did not switch on"; exit 1; }
      printf '%s threads, %s, English only %s: ' $n $kind $english
      EXACT=$exact python3 "$ROOT/tests/llama/compare_shortcut.py" plain.bin short.bin 512 64 $([ $english = 1 ] && echo keep.bin)
    done
  done
done
# the shortcut on a word table stored in 8 bits, with both first looks; only the 4-bit one has to be accurate
python3 "$ROOT/tests/llama/tiny_model.py" tiny-words8.gguf bf16-mxfp4-wq8
for n in 1 4 8; do
  ./e2e tiny-words8.gguf plain.bin $n > plain.out 2> plain.log || [ $? -eq 9 ] || { cat plain.out; echo "8-bit word table failed, $n threads"; exit 1; }
  for bits in 4 1; do
    ATE_SHORTCUT=1 ATE_SHORTCUT_BEST=64 ATE_SHORTCUT_BITS=$bits ./e2e tiny-words8.gguf short.bin $n > short.out 2> short.log || [ $? -eq 9 ] || { cat short.out; echo "shortcut on an 8-bit table failed, $n threads"; exit 1; }
    grep -q "ATE: word shortcut active: $bits-bit first look.*q8_0" short.log || { echo "the $bits-bit first look did not switch on"; exit 1; }
    printf '%s threads, 8-bit word table, %s-bit first look: ' $n $bits
    EXACT=0.02 REPORT_ONLY=$([ $bits = 1 ] && echo 1 || echo 0) \
      python3 "$ROOT/tests/llama/compare_shortcut.py" plain.bin short.bin 512 64
  done
done
# the word-table shortcut check: its table must match an independent recount of the same scores
${CXX:-c++} $ARCH -O2 -std=c++17 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" "$ROOT/tools/shortcut_check.cpp" $LIBS -o "$BUILD/shortcut-check"
printf 'cat 12 w3\nhello there, a second prompt\nthird one\n' > prompts.txt
ATE_ATTN=1 ATE_PACK=1 ./shortcut-check tiny-words.gguf prompts.txt 40 dump.bin > sc.out 2> sc.log || { cat sc.out; echo "shortcut check failed"; exit 1; }
python3 "$ROOT/tests/llama/check_shortcut.py" sc.out dump.bin 512
echo PASS

# ATE_ATTN_BITS (8-bit / 4-bit attention, changes answers): the same numbers llama.cpp gives for those
# weights stored that way, on gpt-oss's table shapes
${CXX:-c++} $ARCH -O2 -std=c++17 -Wno-deprecated-declarations -I"$DIR/include" -I"$DIR/ggml/include" -I"$DIR/ggml/src/ggml-cpu/ate" "$ROOT/tests/llama/small_check.cpp" $LIBS -o "$BUILD/small-check"
./small-check > small.out 2>/dev/null || { grep FAIL small.out; echo "8-bit / 4-bit attention differs from llama.cpp"; exit 1; }
echo "8-bit and 4-bit attention: $(grep -c PASS$ small.out) shape checks PASS"
