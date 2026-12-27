// Đo thời gian của phép trộn trên trọng số thật của 80 lần trộn, theo cách tổ chức vòng lặp và số luồng.
//   toc_do MÔ_HÌNH MẪU.bin SỐ_LUỒNG
#include "qwen25_gguf_tokenizer.hpp"
#include "qwen4_kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
using namespace n100;
constexpr int D = 2048, H = 4, HD = 8192, R = 256;
static double gio() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    GgufModelFile g; g.open_and_parse(argv[1]); const int nt = std::atoi(argv[3]); (void)argc;
    alignas(32) static float r[HD], x[D], x2[D], xn[HD], li[260], lo[256], cg[HD]; float s[H], s2[H]; int k;
    std::FILE *f = std::fopen(argv[2], "rb"); if (std::fread(&k, 4, 1, f) + std::fread(r, 4, HD, f) != 1 + HD) return 1; std::fclose(f);
    struct M { const float *n; const uint8_t *a, *c; }; std::vector<M> m;
    for (int l = 0; l < 40; ++l) for (const char *t : {"attn", "ffn"}) { const std::string p = "blk." + std::to_string(l) + ".hc_" + t; m.push_back({reinterpret_cast<const float *>(g.tensor_ptr(p + "_norm.weight")), g.tensor_ptr(p + "_down_inject.weight"), g.tensor_ptr(p + "_up.weight")}); }
    const std::size_t hang = HD / 32 * 34;
    auto tach = [&](const M &w) { qwen4_hc_mix(r, w.n, nullptr, 0, w.a, 8, w.c, 8, w.a + R * hang, 8, D, H, R, 1e-6f, x, s, nt); };   // ba phép nhân rời
    auto gop = [&](const M &w) { qwen4_hc_mix(r, w.n, w.a, 8, nullptr, 0, w.c, 8, nullptr, 0, D, H, R, 1e-6f, x, s, nt); };          // ghép ma trận, một vùng song song
    double tg[6] = {};
    auto ghep = [&](const M &w) {      // ghép ma trận, mỗi vòng lặp một vùng song song; đo từng bước
        double t0 = gio(), t; auto moc = [&](int i) { t = gio(); tg[i] += t - t0; t0 = t; };
        for (int c = 0; c < H; ++c) q4_rms_norm_vec(r + c * D, w.n + c * D, xn + c * D, D, 1e-6f); moc(0);
        gemv_q8_0_vnni(w.a, xn, li, R + H, HD, nt); moc(1);
        for (int i = 0; i < R; ++i) lo[i] = q4_silu(li[i] * 0.25f); for (int c = 0; c < H; ++c) s[c] = li[R + c] * 0.25f; moc(2);
        gemv_q8_0_vnni(w.c, lo, cg, HD, R, nt); moc(3);
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int i = 0; i < D; ++i) { float a = 0; for (int c = 0; c < H; ++c) a += xn[c * D + i] * q4_sigmoid(cg[c * D + i]); x[i] = a * 0.25f; }
        moc(4);
    };
    auto simd = [&](const M &w) {      // như gop, nhưng sigmoid tính 8 số một lần bằng q4_sigmoid_avx2
        alignas(32) static BlockQ8_0 qa[256], qc[8]; for (int c = 0; c < H; ++c) q4_rms_norm_vec(r + c * D, w.n + c * D, xn + c * D, D, 1e-6f); quantize_row_q8_0_fast(xn, qa, HD);
        #pragma omp parallel num_threads(nt)
        {
            #pragma omp for schedule(static)
            for (int i = 0; i < R + H; ++i) li[i] = vec_dot_q8_0_q8_0_vnni(w.a + i * hang, qa, HD);
            #pragma omp single
            { for (int i = 0; i < R; ++i) lo[i] = q4_silu(li[i] * 0.25f); for (int c = 0; c < H; ++c) s[c] = li[R + c] * 0.25f; quantize_row_q8_0_fast(lo, qc, R); }
            #pragma omp for schedule(static)
            for (int i = 0; i < D; i += 8) {
                __m256 a = _mm256_setzero_ps();
                for (int c = 0; c < H; ++c) { alignas(32) float t[8]; for (int j = 0; j < 8; ++j) t[j] = vec_dot_q8_0_q8_0_vnni(w.c + std::size_t(c * D + i + j) * 272, qc, R); a = _mm256_fmadd_ps(_mm256_loadu_ps(xn + c * D + i), q4_sigmoid_avx2(_mm256_load_ps(t)), a); }
                _mm256_storeu_ps(x + i, _mm256_mul_ps(a, _mm256_set1_ps(0.25f)));
            }
        }
    };
    // bốn cách phải cho cùng kết quả
    double lech[3] = {}; for (const M &w : m) { gop(w); std::copy(x, x + D, x2); std::copy(s, s + H, s2); int i = 0; for (int v = 0; v < 3; ++v) { v == 0 ? tach(w) : v == 1 ? ghep(w) : simd(w); for (i = 0; i < D; ++i) lech[v] = std::max(lech[v], double(std::fabs(x[i] - x2[i]))); for (i = 0; i < H; ++i) lech[v] = std::max(lech[v], double(std::fabs(s[i] - s2[i]))); } }
    std::printf("%2d luồng | lệch lớn nhất so với bản gộp: tách %.1e, ghép %.1e, simd %.1e |", nt, lech[0], lech[1], lech[2]);
    auto do_ = [&](auto &&h) { std::vector<double> t; for (int i = 0; i < 61; ++i) { const double a = gio(); for (const M &w : m) h(w); if (i) t.push_back(gio() - a); } std::sort(t.begin(), t.end()); return t[30]; };
    const double a = do_(tach); std::fill(tg, tg + 6, 0.0); const double b = do_(ghep), c = do_(gop), e = do_(simd);
    std::printf(" ms cho 80 lần trộn: tách %.2f, ghép %.2f, gộp %.2f, gộp + simd %.2f | từng bước của bản ghép (TB):", a, b, c, e);
    for (int i = 0; i < 5; ++i) std::printf(" %.2f", tg[i] / 61);
    alignas(32) static float rr[HD]; std::copy(r, r + HD, rr); double t = gio(); for (int i = 0; i < 8000; ++i) { s[0] = float(i % 7) * 1e-6f; qwen4_hc_combine(rr, x, s, D, H); } std::printf(" | chèn, 80 lần: %.3f\n", (gio() - t) / 100);
    volatile float giu = rr[5]; (void)giu;
}
