// Băng thông và độ trễ khi luồng và dữ liệu ở cùng hoặc khác nút NUMA. Dùng: numa SỐ_LUỒNG NÚT_CPU(0|1|2 = cả hai) NÚT_DỮ_LIỆU(0|1|2 = xen kẽ)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <omp.h>
#include <random>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>
static uint8_t *cap(size_t n, int nut, bool lon) { void *p = mmap(nullptr, n + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); uint8_t *q = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(p) + (2 << 20) - 1) & ~uintptr_t((2 << 20) - 1)); madvise(q, n, lon ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    unsigned long mat = nut == 2 ? 3 : 1ul << nut; if (syscall(SYS_mbind, q, n, nut == 2 ? 3 : 2, &mat, 64ul, 0u)) { std::perror("mbind"); std::exit(1); } return q; }   // 2 = MPOL_BIND, 3 = MPOL_INTERLEAVE
static void ghim(int l, int nut) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(nut == 2 ? l : 2 * l + nut, &s); sched_setaffinity(0, sizeof s, &s); }   // máy này: CPU chẵn ở nút 0, CPU lẻ ở nút 1
int main(int, char **a) {
    const int T = std::atoi(a[1]), c = std::atoi(a[2]), d = std::atoi(a[3]); const size_t n = (T == 1 ? 1ull : 6ull) << 30, b = n / T / 4096 * 4096; uint8_t *p = cap(n, d, true); double nhanh = 1e9; long long s = 0;
    #pragma omp parallel num_threads(T)
    { const int l = omp_get_thread_num(); ghim(l, c); std::memset(p + l * b, 1, b); }
    for (int k = 0; k < 5; ++k) { const double t = omp_get_wtime();
        #pragma omp parallel num_threads(T) reduction(+ : s)
        { const uint8_t *q = p + omp_get_thread_num() * b; __m512i v = _mm512_setzero_si512(); const size_t m = b / 4 / 64 * 64; for (size_t i = 0; i < m; i += 64) for (int j = 0; j < 4; ++j) v = _mm512_add_epi64(v, _mm512_loadu_si512(q + j * m + i)); s += _mm512_reduce_add_epi64(v); }
        nhanh = std::min(nhanh, omp_get_wtime() - t); }
    std::printf("%2d luồng | CPU %d | dữ liệu %d | %6.1f GB/s", T, c, d, n / nhanh / 1e9);
    if (T == 1) for (bool lon : {true, false}) { const size_t m = 256 << 20, z = m / 64; uint8_t *q = cap(m, d, lon); std::vector<uint32_t> h(z); std::iota(h.begin(), h.end(), 0u); std::shuffle(h.begin(), h.end(), std::mt19937(1)); for (size_t i = 0; i < z; ++i) { const uint32_t e = h[(i + 1) % z]; std::memcpy(q + size_t(h[i]) * 64, &e, 4); }
        uint32_t e = h[0]; const int lan = 3000000; const double t = omp_get_wtime(); for (int i = 0; i < lan; ++i) std::memcpy(&e, q + size_t(e) * 64, 4); s += e; std::printf(" | trễ, trang %s: %.0f ns", lon ? "2 MB" : "4 KB", (omp_get_wtime() - t) / lan * 1e9); }
    std::printf("%s\n", s == 1 ? " " : "");
}
