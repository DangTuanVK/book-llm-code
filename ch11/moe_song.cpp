// Bốn cách chia việc của khối MoE cho các luồng, trên trọng số thật và danh sách chuyên gia thật. Dùng: moe_song MÔ_HÌNH TỆP_MOE SỐ_LUỒNG [ram|tep]
#include "qwen4_kernels.hpp"
#include "moe_hai_pha.hpp"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
using namespace n100; constexpr int D = 2048, H = 512, L = 40;
struct Tang { const uint8_t *p[3], *s[3]; uint32_t t[3], ts[3]; size_t b[3]; }; struct Ghi { uint16_t e[8]; float w[8], khac[8]; };
int main(int argc, char **argv) {
    GgufModelFile g; g.open_and_parse(argv[1]); const int T = std::atoi(argv[3]); const bool ram = argc > 4 && std::string(argv[4]) == "ram"; std::vector<Tang> M(L); const char *ten[3] = {"gate", "up", "down"};
    for (int l = 0; l < L; ++l) for (int j = 0; j < 3; ++j) { const std::string p = "blk." + std::to_string(l) + ".ffn_" + ten[j]; auto &m = M[l]; m.p[j] = g.tensor_ptr(p + "_exps.weight"); m.t[j] = g.get_tensor(p + "_exps.weight").type; m.s[j] = g.tensor_ptr(p + "_shexp.weight"); m.ts[j] = g.get_tensor(p + "_shexp.weight").type; m.b[j] = j < 2 ? H * ggml_row_bytes(m.t[j], D) : D * ggml_row_bytes(m.t[j], H); }
    std::ifstream f(argv[2], std::ios::binary); constexpr int N = 24; std::vector<Ghi> G(N * L); f.seekg(100 * L * sizeof(Ghi)); f.read(reinterpret_cast<char *>(G.data()), N * L * sizeof(Ghi)); if (!f) return 1;
    std::vector<AlignedBuffer<uint8_t>> ban; if (ram) for (int l = 0; l < L; ++l) for (int j = 0; j < 3; ++j) { ban.emplace_back(256 * M[l].b[j], true); uint8_t *q = ban.back().data(); const uint8_t *p = M[l].p[j]; const size_t b = M[l].b[j];
        #pragma omp parallel for num_threads(T)
        for (int e = 0; e < 256; ++e) std::memcpy(q + e * b, p + e * b, b);
        M[l].p[j] = q; }
    std::vector<float> x(D), y(D), h(D), chuan; std::mt19937 r(1); std::normal_distribution<float> n01; for (auto &v : x) v = n01(r); double byte = 0; for (int k = 0; k < N * L; ++k) for (int j = 0; j < 3; ++j) byte += 8 * M[k % L].b[j] + (j < 2 ? H * ggml_row_bytes(M[k % L].ts[j], D) : D * ggml_row_bytes(M[k % L].ts[j], H));
    auto viec = [&](int k, moi::ViecMoe *v) { const auto &m = M[k % L]; v[0] = {m.s[0], m.s[1], m.s[2], m.ts[0], m.ts[1], m.ts[2], 0.5f}; for (int i = 0; i < 8; ++i) { const size_t e = G[k].e[i]; v[i + 1] = {m.p[0] + e * m.b[0], m.p[1] + e * m.b[1], m.p[2] + e * m.b[2], m.t[0], m.t[1], m.t[2], G[k].w[i]}; } };
    auto mot = [&](const moi::ViecMoe &v, float *a, float *b, float *o, int t) { gemv_ggml_avx2(v.g, v.tg, x.data(), a, H, D, t); gemv_ggml_avx2(v.u, v.tu, x.data(), b, H, D, t); for (int i = 0; i < H; ++i) a[i] = q4_silu(a[i]) * b[i]; gemv_ggml_avx2(v.d, v.td, a, o, D, H, t); };
    static float rieng[64][D]; const char *cach[4] = {"chia hàng, từng ma trận", "mỗi luồng một chuyên gia, tĩnh", "mỗi luồng một chuyên gia, động", "một vùng, hai pha"};
    for (int c = 0; c < 4; ++c) {
        double nhanh = 1e9; double lech = 0; std::vector<float> ket; std::vector<double> tg; const int lap = T < 4 ? 3 : 9;
        for (int q = 0; q < lap; ++q) { ket.clear(); const double t0 = omp_get_wtime();
            for (int k = 0; k < N * L; ++k) { moi::ViecMoe v[9]; viec(k, v);
                if (c == 0) { float a[H], b[H]; std::fill(y.begin(), y.end(), 0.f); for (int e = 0; e < 9; ++e) { mot(v[e], a, b, h.data(), T); for (int i = 0; i < D; ++i) y[i] += v[e].w * h[i]; } }
                else if (c < 3) { const int nt = std::min(T, 9);
                    #pragma omp parallel num_threads(nt)
                    { float a[H], b[H], o[D], *s = rieng[omp_get_thread_num()]; std::memset(s, 0, sizeof rieng[0]);
                        if (c == 1) {
                            #pragma omp for schedule(static, 1)
                            for (int e = 0; e < 9; ++e) { mot(v[e], a, b, o, 1); for (int i = 0; i < D; ++i) s[i] += v[e].w * o[i]; }
                        } else {
                            #pragma omp for schedule(dynamic, 1)
                            for (int e = 0; e < 9; ++e) { mot(v[e], a, b, o, 1); for (int i = 0; i < D; ++i) s[i] += v[e].w * o[i]; }
                        } }
                    std::fill(y.begin(), y.end(), 0.f); for (int t = 0; t < nt; ++t) for (int i = 0; i < D; ++i) y[i] += rieng[t][i]; }
                else moi::moe_hai_pha(v, 9, x.data(), y.data(), D, H, T, q4_silu);
                if (q == 0) ket.insert(ket.end(), y.begin(), y.end()); }
            const double t = (omp_get_wtime() - t0) / N * 1e3; tg.push_back(t); if (q == 0) { if (c == 0) chuan = ket; else for (size_t i = 0; i < ket.size(); ++i) lech = std::max(lech, double(std::fabs(ket[i] - chuan[i]))); } }
        tg.erase(tg.begin()); std::sort(tg.begin(), tg.end()); nhanh = tg[tg.size() / 2]; std::printf("%2d luồng | %s | %s | %.2f ms/token | %.1f GB/s | lệch %.1e\n", T, ram ? "trang 2 MB" : "tệp ánh xạ", cach[c], nhanh, byte / N / nhanh / 1e6, lech); std::fflush(stdout);
    }
    if (T == 1) { double t0 = omp_get_wtime(); float s = 0; for (int q = 0; q < 2000; ++q) { for (int i = 0; i < H; ++i) h[i] = q4_silu(x[i]) * x[i + H]; x[q % D] += 1e-6f; s += h[q % H]; } std::printf("# SiLU 512 số: %.2f us (%g)\n", (omp_get_wtime() - t0) / 2000 * 1e6, s); std::printf("# MB mỗi token: %.0f\n", byte / N / 1e6); }
}
