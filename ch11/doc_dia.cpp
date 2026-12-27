// Đọc ngẫu nhiên từ SSD bằng O_DIRECT theo ba cách: lần lượt, nhóm luồng pread, và một luồng gửi bất đồng bộ (libaio, gọi thẳng nhân hệ điều hành). Dùng: doc_dia TỆP
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <linux/io_uring.h>
#include <random>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
static double giay() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double cpu() { rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_utime.tv_sec + r.ru_stime.tv_sec + 1e-6 * (r.ru_utime.tv_usec + r.ru_stime.tv_usec); }
int main(int, char **a) {
    io_uring_params ip{}; std::printf("io_uring trên máy này: %s\n", syscall(SYS_io_uring_setup, 8, &ip) < 0 ? "không có" : "có");
    const int f = open(a[1], O_RDONLY | O_DIRECT); if (f < 0) return 1; const off_t dai = lseek(f, 0, SEEK_END); std::mt19937_64 g(std::random_device{}()); uint8_t *dem = static_cast<uint8_t *>(std::aligned_alloc(4096, 256ull << 20));
    for (size_t kt : {size_t(4096), size_t(2) << 20}) for (int q : {1, 2, 4, 8, 16, 32, 64, 128}) { if (kt > 4096 && q > 32) continue; const int n = kt > 4096 ? std::max(150, 40 * q) : std::max(4000, 600 * q); std::vector<off_t> o(n); auto moi = [&] { for (auto &x : o) x = off_t(g() % (dai / kt - 1)) * kt; };
        for (int c = 0; c < 2; ++c) { moi(); std::vector<double> tre(n); const double u0 = cpu(), t0 = giay(); std::atomic<bool> hong{false};
            if (c == 0) { std::atomic<int> k{0}; std::vector<std::thread> v; for (int i = 0; i < q; ++i) v.emplace_back([&, i] { for (int j; (j = k++) < n;) { const double t = giay(); if (pread(f, dem + i * kt, kt, o[j]) != ssize_t(kt)) hong = true; tre[j] = giay() - t; } }); for (auto &t : v) t.join(); }
            else { aio_context_t x = 0; if (syscall(SYS_io_setup, q, &x)) return 1; std::vector<iocb> cb(q); std::vector<io_event> e(q); std::vector<double> bd(q); std::vector<int> so(q); int gui = 0, xong = 0; auto nap = [&](int s) { iocb &z = cb[s]; std::memset(&z, 0, sizeof z); z.aio_lio_opcode = IOCB_CMD_PREAD; z.aio_fildes = f; z.aio_buf = uint64_t(dem + s * kt); z.aio_nbytes = kt; z.aio_offset = o[gui]; z.aio_data = s; so[s] = gui++; bd[s] = giay(); };
                std::vector<iocb *> p; for (int s = 0; s < q; ++s) { nap(s); p.push_back(&cb[s]); } if (syscall(SYS_io_submit, x, q, p.data()) != q) return 1;
                while (xong < n) { const long r = syscall(SYS_io_getevents, x, 1, q, e.data(), nullptr); const double t = giay(); p.clear(); for (long i = 0; i < r; ++i) { const int s = int(e[i].data); if (e[i].res != int64_t(kt)) hong = true; tre[so[s]] = t - bd[s]; ++xong; if (gui < n) { nap(s); p.push_back(&cb[s]); } } if (!p.empty() && syscall(SYS_io_submit, x, p.size(), p.data()) != long(p.size())) return 1; }
                syscall(SYS_io_destroy, x); }
            const double t = giay() - t0, u = cpu() - u0; std::sort(tre.begin(), tre.end()); std::printf("%4zu KB | sâu %3d | %-13s | %8.0f lần/s | %6.3f GB/s | trễ trung vị %7.3f ms, 99%% %7.3f | CPU %5.1f us mỗi lần%s\n", kt >> 10, q, c ? "bất đồng bộ" : "nhóm luồng", n / t, n * double(kt) / t / 1e9, tre[n / 2] * 1e3, tre[n * 99 / 100] * 1e3, u / n * 1e6, hong ? " | HỎNG" : ""); std::fflush(stdout); } }
}
