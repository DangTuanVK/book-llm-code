// Thời gian đọc 16 hàng Engram của một token bằng O_DIRECT (không qua page cache). Dùng: doc_engram ENGRAM.gguf
#include "qwen4_kernels.hpp"
#include <chrono>
#include <cstdio>
#include <random>
using namespace n100;
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int, char **argv) {
    Qwen4EngramIoReader r; r.open_from_gguf(argv[1], 16, 128); std::mt19937_64 g(std::random_device{}()); std::vector<float> e(2048 * 8);
    std::printf("kiểu %u, %zu byte mỗi hàng\n", r.ggml_type, r.row_bytes);
    auto in = [](const char *t, std::vector<double> v) { std::sort(v.begin(), v.end()); std::printf("%-34s trung vị %.3f ms, 90%% %.3f, 99%% %.3f, lớn nhất %.3f\n", t, v[v.size() / 2], v[v.size() * 9 / 10], v[v.size() * 99 / 100], v.back()); };
    auto hang = [&](int32_t *h) { for (int i = 0; i < 16; ++i) h[i] = int32_t(i * 10000000 + g() % 10000000); };
    std::vector<double> a, b, c, d; for (int k = 0; k < 400; ++k) { int32_t h[128]; hang(h); double t = ms(); r.gather_rows(h, e.data()); a.push_back(ms() - t);
        t = ms(); r.gather_rows(h, e.data()); d.push_back(ms() - t);
        if (k < 100) { hang(h); t = ms(); std::vector<uint8_t> buf(12288); uint8_t *p = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(buf.data()) + 4095) & ~uintptr_t(4095)); for (int i = 0; i < 16; ++i) { const uint64_t o = r.tensor_file_off + uint64_t(h[i]) * r.row_bytes; if (::pread(r.direct_fd, p, 8192, off_t(o / 4096 * 4096)) <= 0) return 1; } b.push_back(ms() - t);
            for (int j = 0; j < 8; ++j) hang(h + 16 * j); t = ms(); r.submit_async_batch(h, 8); r.wait_and_dequant_batch(e.data(), 8); c.push_back(ms() - t); } }
    in("16 hàng, một lô:", a); in("đọc lại đúng 16 hàng đó:", d); in("16 hàng, lần lượt từng hàng:", b); in("8 token, một lô 128 hàng:", c);
}
