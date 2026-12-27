// Chi phí của một vùng song song OpenMP rỗng và của một rào; thời gian phép nhân Q8_0 theo số hàng. Dùng: rao SỐ_LUỒNG
#include "kernel_gguf_qk.hpp"
#include "memory_allocator.hpp"
#include <algorithm>
#include <cstdio>
#include <omp.h>
#include <random>
using namespace n100;
template <class F> double do_us(int n, F f) { std::vector<double> v; for (int k = 0; k < 7; ++k) { const double t = omp_get_wtime(); for (int i = 0; i < n; ++i) f(); v.push_back((omp_get_wtime() - t) / n * 1e6); } std::sort(v.begin(), v.end()); return v[3]; }
int main(int, char **a) {
    const int T = std::atoi(a[1]); volatile int z = 0; const bool ngu = std::getenv("OMP_WAIT_POLICY") && std::getenv("OMP_WAIT_POLICY")[0] == 'P'; const int n = ngu ? 1500 : 20000;
    const double v = do_us(n, [&] {
        #pragma omp parallel num_threads(T)
        { if (omp_get_thread_num() == 0) z = 1; }
    });
    double r = 0;
    #pragma omp parallel num_threads(T)
    { for (int k = 0; k < 2; ++k) { 
        #pragma omp barrier
        const double t = omp_get_wtime(); for (int i = 0; i < n; ++i) {
            #pragma omp barrier
        }
        #pragma omp master
        r = (omp_get_wtime() - t) / n * 1e6; } }
    std::printf("%2d luồng | vùng rỗng %.2f us | rào %.2f us\n", T, v, r); if (ngu) return 0;
    constexpr int K = 2048; const size_t rb = K / 32 * 34, B = size_t(3) << 30; AlignedBuffer<uint8_t> w(B, true); const uint16_t buoc = 0x1000; 
    #pragma omp parallel for num_threads(24)
    for (size_t i = 0; i < B / 34; ++i) { std::memcpy(w.data() + i * 34, &buoc, 2); std::memset(w.data() + i * 34 + 2, int(i % 100) - 50, 32); }
    std::vector<float> x(K, 0.7f), y(32768); std::mt19937_64 g(1);
    for (int M : {32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}) { const size_t hang = B / rb - M; const int lan = std::max(40, int(std::min<size_t>(4000, size_t(T) * 600000000 / (M * rb) / 2)));
        const double t = do_us(lan, [&] { gemv_q8_0_vnni(w.data() + g() % hang * rb, x.data(), y.data(), M, K, T); }); std::printf("%2d luồng | %5d hàng | %8.1f KB | %8.2f us | %6.1f GB/s\n", T, M, M * rb / 1e3, t, M * rb / t / 1e3); }
}
