// SNR của y = Wx với ma trận Q6_K ở tầng 36: kernel của engine (x theo khối 256) và kernel theo khối 32. Dùng dữ liệu của chương 5.
// Dùng: do_q6k THƯ_MỤC_CHƯƠNG_5 TỆP.gguf
#include "kernel_moi.hpp"
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
using namespace n100;
int main(int, char **a) {
    const std::string W = a[1]; long A = 0, B = 0; int k, K = 0, M = 0; { std::ifstream f(W + "/vung.txt"); std::string t; while (f >> t >> A >> B >> k >> K >> M) if (t == "L36.down") break; }
    std::vector<float> goc(std::size_t(K) * M); { std::ifstream f(W + "/goc/L36.down.bf16", std::ios::binary); std::vector<uint16_t> u(goc.size()); f.read((char *)u.data(), long(2 * u.size())); dequant_row_bf16((const uint8_t *)u.data(), goc.data(), int(goc.size())); }
    const int fd = open(a[2], O_RDONLY); struct stat st; fstat(fd, &st); const auto *tep = (const uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    std::ifstream f(W + "/x.bin", std::ios::binary); long h[3]; double s = 0, e[3] = {}; int n = 0; const std::size_t rb = ggml_row_bytes(14, K); std::vector<float> w(K);
    while (n < 120 && f.read((char *)h, 24)) { std::vector<float> x(h[2]); f.read((char *)x.data(), 4 * h[2]); if (h[0] < A || h[0] >= B) continue;
        const long m0 = (h[0] - A) / long(rb); BlockQ8_0 q[16]; BlockQ8K y[2]; quantize_row_q8_0_fast(x.data(), q, K); quantize_row_q8_k(x.data(), y, K);
        for (long m = 0; m < h[1]; ++m) { const uint8_t *p = tep + h[0] + m * rb; double d = 0, c = 0; dequant_row_q6_k(p, w.data(), K); for (int i = 0; i < K; ++i) { d += double(goc[(m0 + m) * K + i]) * x[i]; c += double(w[i]) * x[i]; }
            const double v[3] = {c, vec_dot_q6_k_q8_k_vnni(p, y, K), moi::dot_q6_k_q8_0(p, q, K)}; s += d * d; for (int i = 0; i < 3; ++i) e[i] += (v[i] - d) * (v[i] - d); } ++n; }
    std::printf("%d vector, SNR (dB): x chính xác %.2f, engine %.2f, khối 32 %.2f\n", n, 10 * std::log10(s / e[0]), 10 * std::log10(s / e[1]), 10 * std::log10(s / e[2]));
}
