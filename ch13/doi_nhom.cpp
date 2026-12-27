// Chi phí khi hai vùng song song liên tiếp dùng số luồng khác nhau. Dùng: doi_nhom SỐ_LUỒNG_LỚN
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
int main(int, char **a) {
    const int n = std::atoi(a[1]), L = 2000; volatile int x[64 * 16] = {};
    auto vung = [&](int t) {
        #pragma omp parallel num_threads(t)
        x[omp_get_thread_num() * 16] = 1;
    };
    for (int b : {n, 2, 4, 8}) { if (b > n) continue; for (int i = 0; i < 50; ++i) vung(b), vung(n);
        const double t = omp_get_wtime(); for (int i = 0; i < L; ++i) vung(b), vung(n); std::printf("%2d rồi %2d luồng: %.1f us mỗi cặp vùng\n", b, n, 1e6 * (omp_get_wtime() - t) / L); }
}
