// Độ trễ và thông lượng của vài lệnh vector, theo chu kỳ của nhân. Dùng: taskset -c 4 do_lenh
#include "dem.hpp"
#include <immintrin.h>
#include <algorithm>
#define LAP8(X) X X X X X X X X
static Dem D; static double g = 1e9;
template <class F> static double do_(F f, double n) { double t = 1e9; for (int r = 0; r < 40; ++r) { const auto a = D.chu_ky(); f(); t = std::min(t, double(D.chu_ky() - a) / n); } return t; }
constexpr long N = 20000;
// tre: mỗi lệnh chờ kết quả lệnh trước. thong: 10 thanh ghi độc lập, đủ che độ trễ.
#define TRE(L, R)   do_([] { asm volatile("mov %0, %%ecx\n1:\n" LAP8(L " %%" R "1, %%" R "2, %%" R "0\n") "dec %%ecx\njnz 1b\n" :: "i"((int)N) : "ecx", "xmm0", "xmm1", "xmm2", "cc"); }, 8.0 * N)
#define THONG(L, R) do_([] { asm volatile("mov %0, %%ecx\n1:\n" L " %%" R "14, %%" R "15, %%" R "0\n" L " %%" R "14, %%" R "15, %%" R "1\n" L " %%" R "14, %%" R "15, %%" R "2\n" L " %%" R "14, %%" R "15, %%" R "3\n" L " %%" R "14, %%" R "15, %%" R "4\n" L " %%" R "14, %%" R "15, %%" R "5\n" L " %%" R "14, %%" R "15, %%" R "6\n" L " %%" R "14, %%" R "15, %%" R "7\n" L " %%" R "14, %%" R "15, %%" R "8\n" L " %%" R "14, %%" R "15, %%" R "9\n" "dec %%ecx\njnz 1b\n" :: "i"((int)N) : "ecx", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "cc"); }, 10.0 * N)
#define MOT(L, R) std::printf("%-12s %s  độ trễ %.2f  lệnh mỗi chu kỳ %.2f\n", L, R, TRE(L, R), 1 / THONG(L, R))
#define NOI(L, R) std::printf("%-12s %s  độ trễ --    lệnh mỗi chu kỳ %.2f\n", L, R, 1 / THONG(L, R))
int main() {
    asm volatile("vpxor %%xmm0,%%xmm0,%%xmm0\nvpxor %%xmm1,%%xmm1,%%xmm1\nvpxor %%xmm2,%%xmm2,%%xmm2\nvpxor %%xmm14,%%xmm14,%%xmm14\nvpxor %%xmm15,%%xmm15,%%xmm15" ::: "xmm0", "xmm1", "xmm2", "xmm14", "xmm15");
    MOT("vpdpbusd", "ymm"); MOT("vpdpbusd", "zmm"); MOT("vfmadd231ps", "ymm"); MOT("vfmadd231ps", "zmm");
    NOI("vpmaddubsw", "ymm"); NOI("vpmaddwd", "ymm"); NOI("vpaddd", "ymm"); NOI("vpsignb", "ymm"); NOI("vpshufb", "ymm"); NOI("vpmulld", "ymm");
}
