// Tốc độ của kernel tra bảng A2-4L, A2-8L so với Q4_K, Q8_0 của engine. Dùng: kernel SỐ_LUỒNG
#include "kernel_a2_4l_tile256.hpp"
#include <chrono>
#include <cstdio>
#include <random>
using namespace n100;
template <class F> static double giay(F f, int lap) { double t = 1e9; for (int i = 0; i < 5; ++i) { const auto a = std::chrono::steady_clock::now(); for (int j = 0; j < lap; ++j) f(); t = std::min(t, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() / lap); } return t; }
int main(int, char **a) {
    const int nt = std::atoi(a[1]), M = 512, K = 2048; std::mt19937_64 g(1); std::normal_distribution<float> n; std::vector<float> W(std::size_t(M) * K), x(K), y(16384); for (auto &v : W) v = n(g); for (auto &v : x) v = n(g);
    const auto a4 = pack_a2_4l_tile256_from_f32(W.data(), M, K, true, 7); const auto a8 = pack_a2_8l_tile256_from_f32(W.data(), M, K, true, 7); A24LTile256Activation act;
    struct D { const char *ten; std::size_t byte; int kieu; }; const D ds[] = {{"A2-4L", a4.byte_size(), 0}, {"A2-8L", a8.byte_size(), 1}, {"Q4_K", M * ggml_row_bytes(12, K), 2}, {"Q8_0", M * ggml_row_bytes(8, K), 3}};
    if (nt == 1) for (int k : {512, 2048, 4096}) std::printf("chuẩn bị x, %4d phần tử: %.2f us\n", k, 1e6 * giay([&] { static float z[4096]; for (int i = 0; i < k; ++i) z[i] = x[i % K]; prepare_a2_4l_tile256_act(z, k, true, 7, act, z); }, 2000));
    prepare_a2_4l_tile256_act(x.data(), K, true, 7, act);
    for (auto &d : ds) {
        std::vector<uint8_t> goc(d.byte); if (d.kieu == 0) std::memcpy(goc.data(), a4.data.data(), d.byte); else if (d.kieu == 1) std::memcpy(goc.data(), a8.data.data(), d.byte); else for (std::size_t i = 0; i < d.byte; ++i) goc[i] = uint8_t(g()) & 0x33;
        const std::size_t so = (std::size_t(2) << 30) / d.byte; AlignedBuffer<uint8_t> r(so * d.byte, false);
        #pragma omp parallel for num_threads(nt)
        for (std::size_t i = 0; i < so; ++i) std::memcpy(r.data() + i * d.byte, goc.data(), d.byte);
        auto nhan = [&](const uint8_t *p, int t) { if (d.kieu == 0) gemv_a2_4l_tile256_raw(p, M, K, act, y.data(), t); else if (d.kieu == 1) gemv_a2_8l_tile256_raw(p, M, K, act, y.data(), t); else gemv_ggml_avx2(p, d.kieu == 2 ? 12 : 8, x.data(), y.data(), M, K, t); };
        const double mk = double(M) * K / 1e9; double tc = 0; if (nt == 1) tc = giay([&] { nhan(r.data(), 1); }, 200); const double tr = giay([&] { for (std::size_t i = 0; i < so; ++i) nhan(r.data() + i * d.byte, nt); }, 1) / so;
        if (nt == 1) std::printf("%-6s | %.4f bit | 1 luồng, trong cache: %.1f tỷ trọng số/s, %.1f GB/s\n", d.ten, 8.0 * d.byte / M / K, mk / tc, d.byte / tc / 1e9);
        std::printf("%-6s | %2d luồng, từng chuyên gia trong RAM: %.1f tỷ trọng số/s, %.1f GB/s\n", d.ten, nt, mk / tr, d.byte / tr / 1e9); std::fflush(stdout);
    }
}
