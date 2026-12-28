// Lossless packing of BF16 weight matrices into about 12.3 bits a value, unpacked while they are read.
// Decoding one token is limited by memory bandwidth, so fewer bytes per token is what makes it faster.
//
// A BF16 value is a sign, 8 exponent bits and 7 mantissa bits. Nearly all weights that sit together have
// close exponents, so a block of 32 values is stored as:
//   1 byte    the block's base: the largest upper-7-exponent-bits value in it
//   16 bytes  4 bits a value: the sign, and how far below the base it is (0 to 6; 7 means "exception")
//   32 bytes  each value's low byte, unchanged (lowest exponent bit and mantissa)
// A value too far below the base is kept whole in a per-row exception list, so nothing is ever rounded.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ate {

constexpr int kPackBlock = 32;          // values in a block
constexpr size_t kPackBlockBytes = 49;  // bytes it packs into

struct PackedBf16 {
  int64_t n_row = 0, n_col = 0, n_block = 0;  // n_block: blocks in each row
  std::vector<uint8_t> data;                  // n_row * n_block * kPackBlockBytes
  std::vector<uint64_t> exc_start;            // n_row + 1 positions in the two lists below
  std::vector<uint32_t> exc_col;
  std::vector<uint16_t> exc_value;

  size_t bytes() const { return data.size() + exc_start.size() * 8 + exc_col.size() * 6; }
};

// Read-ahead: how many bytes ahead of its place a heavy reading loop asks for data (0: not at all).
// Changes no result. Set from ATE_AHEAD at start; tools/speed_check.cpp changes it between steps.
extern int read_ahead;

// Asks for the cache line `bytes` past p. Asking past the end of the data does nothing.
inline void ask_ahead(const void * p, int bytes) {
  __builtin_prefetch(reinterpret_cast<const void *>(reinterpret_cast<uintptr_t>(p) + bytes), 0, 3);
}

// Whether this CPU can run the decoder and kernel (AVX2 and FMA).
bool bf16_pack_supported();

// w holds n_row rows of n_col values.
PackedBf16 bf16_pack(const uint16_t * w, int64_t n_row, int64_t n_col);

// Writes the n_col values of one row back, through the same decoder the kernel uses.
void bf16_unpack_row(const PackedBf16 & p, int64_t row, uint16_t * out);

// y[r] = row r times x, for rows r in [begin, end). x holds n_block * kPackBlock values, zero after n_col.
void bf16_packed_gemv(const PackedBf16 & p, const float * x, float * y, int64_t begin, int64_t end);

}  // namespace ate
