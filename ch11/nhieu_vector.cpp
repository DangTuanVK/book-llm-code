// Nhân một ma trận Q8_0 trong bộ nhớ chính với B vector trong một lượt đọc. Dùng: nhieu_vector SỐ_LUỒNG
#include "kernel_gguf_qk.hpp"
#include "memory_allocator.hpp"
#include <algorithm>
#include <cstdio>
#include <omp.h>
#include <random>
using namespace n100;
int main(int, char **a) {
    const int T = std::atoi(a[1]); constexpr int K = 2048; const size_t rb = K / 32 * 34, M = (T < 4 ? 200000000 : 1200000000) / rb; AlignedBuffer<uint8_t> w(M * rb, true); const uint16_t buoc = 0x1000;
    #pragma omp parallel for num_threads(T)
    for (size_t i = 0; i < M * rb / 34; ++i) { std::memcpy(w.data() + i * 34, &buoc, 2); std::memset(w.data() + i * 34 + 2, int(i % 100) - 50, 32); }
    std::vector<std::vector<BlockQ8_0>> x(64, std::vector<BlockQ8_0>(64)); std::mt19937 g(1); std::normal_distribution<float> n; for (auto &v : x) { float f[K]; for (float &u : f) u = n(g); quantize_row_q8_0_fast(f, v.data(), K); }
    std::vector<float> y(M * 64);
    for (int B : {1, 2, 4, 8, 16, 32, 64}) { std::vector<double> d;
        for (int k = 0; k < 6; ++k) { const double t = omp_get_wtime();
            #pragma omp parallel for schedule(static) num_threads(T)
            for (size_t m = 0; m < M / 16; ++m)                       // 16 hàng (35 KB) nằm trong cache khi nhân với cả B vector
                for (int b = 0; b < B; ++b) for (size_t i = 16 * m; i < 16 * m + 16; ++i) y[i * 64 + b] = vec_dot_q8_0_q8_0_vnni(w.data() + i * rb, x[b].data(), K);
            if (k) d.push_back(omp_get_wtime() - t); }
        std::sort(d.begin(), d.end()); const double t = d[2]; std::printf("%2d luồng | B = %2d | %6.1f GB/s đọc từ bộ nhớ | %7.1f GB/s nếu đọc lại cho từng vector\n", T, B, M * rb / t / 1e9, B * double(M * rb) / t / 1e9); }
}
