/* Băng thông đọc bộ nhớ. Mỗi luồng cộng một mảng riêng (tổng 6 GB), đọc theo S dòng dữ liệu song song (S = 1, 4, 8, 16);
   in lần nhanh nhất trong 4 lần của mỗi S.
   gcc -O3 -march=native -fopenmp bang_thong.c -o bang_thong
   Mỗi số luồng chạy riêng, ghim mỗi luồng vào một lõi: OMP_PROC_BIND=close OMP_PLACES="{0}:$t:2" ./bang_thong $t */
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    int t = argc > 1 ? atoi(argv[1]) : 1, ss[] = {1, 4, 8, 16}; size_t n = (6ULL << 30) / t / 4096 * 4096; char *p[64]; long long kiem = 0;
    #pragma omp parallel num_threads(t)
    { int k = omp_get_thread_num(); p[k] = aligned_alloc(4096, n); memset(p[k], 1, n); }
    printf("%2d luồng, GB/s:", t);
    for (int i = 0; i < 4; i++) {
        int S = ss[i]; double nhanh = 1e9;
        for (int r = 0; r < 4; r++) {
            double a = omp_get_wtime(); long long s = 0;
            #pragma omp parallel num_threads(t) reduction(+ : s)
            {
                char *q = p[omp_get_thread_num()]; size_t b = n / S; __m512i v = _mm512_setzero_si512();
                for (size_t j = 0; j < b; j += 64)
                    for (int c = 0; c < S; c++) v = _mm512_add_epi64(v, _mm512_load_si512(q + c * b + j));
                s += _mm512_reduce_add_epi64(v);
            }
            a = omp_get_wtime() - a; if (a < nhanh) nhanh = a; kiem += s;
        }
        printf("  %d dòng %.1f", S, n * (double)t / nhanh / 1e9);
    }
    printf("  (kiểm %lld)\n", kiem);
}
