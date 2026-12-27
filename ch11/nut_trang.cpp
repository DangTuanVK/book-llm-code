// Nút NUMA chứa các trang của một tệp đang nằm trong page cache. Dùng: nut_trang TỆP [SỐ_MẪU]
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>
int main(int argc, char **argv) {
    const int f = open(argv[1], O_RDONLY); struct stat st; if (f < 0 || fstat(f, &st)) return 1;
    const long S = argc > 2 ? std::atol(argv[2]) : 100000, P = 4096, N = st.st_size / P; char *p = static_cast<char *>(mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, f, 0));
    std::vector<unsigned char> co(1); long dem[8] = {}, cache = 0; volatile char x = 0;
    for (long i = 0; i < S; ++i) {
        void *q = p + (N / S * i) * P; if (mincore(q, P, co.data()) || !(co[0] & 1)) continue;   // bỏ qua trang chưa có trong page cache
        ++cache; x = x + *static_cast<char *>(q); int nut = -1; syscall(SYS_move_pages, 0, 1L, &q, nullptr, &nut, 0); if (nut >= 0 && nut < 8) ++dem[nut];
    }
    std::printf("%ld mẫu, %ld trang trong page cache\n", S, cache); for (int i = 0; i < 8; ++i) if (dem[i]) std::printf("nút %d: %ld (%.1f%%)\n", i, dem[i], 100.0 * dem[i] / cache);
}
