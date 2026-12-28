// Shared between kernels.cpp and kernels_avx2.cpp only.
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#define ATE_X86 1
#endif

#define ATE_REP10(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9)
#define ATE_REP20(M) ATE_REP10(M) M(10) M(11) M(12) M(13) M(14) M(15) M(16) M(17) M(18) M(19)

#ifdef ATE_X86
namespace ate {
float fma_avx2(uint64_t iters, float mul, float add);
int64_t dot_i8_avx2(const int8_t* a, const int8_t* x, size_t n);
int64_t q4_rows_avx2(const uint8_t* w, const int8_t* x, size_t rows);
uint64_t read_avx2(const uint8_t* p, size_t bytes);
uint64_t read_prefetch_avx2(const uint8_t* p, size_t bytes);
}  // namespace ate
#endif
