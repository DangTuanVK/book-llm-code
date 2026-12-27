// Đo thời gian trộn theo lô (qwen4_hc_mix_batch) trên trọng số thật của 80 lần trộn, lô 1 đến 4 token.
//   toc_do_lo MÔ_HÌNH MẪU.bin SỐ_LUỒNG
#include "qwen25_gguf_tokenizer.hpp"
#include "qwen4_kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
using namespace n100;
constexpr int D = 2048, H = 4, HD = 8192, R = 256;
static double gio() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int, char **argv) {
    GgufModelFile g; g.open_and_parse(argv[1]); const int nt = std::atoi(argv[3]);
    alignas(32) static float r[4][HD], x[4][D], x1[D]; float s[4][H], s1[H]; int k;
    std::FILE *f = std::fopen(argv[2], "rb");      // bốn mẫu đầu: các nhánh thật của mô hình
    for (int b = 0; b < 4; ++b) if (std::fread(&k, 4, 1, f) + std::fread(r[b], 4, HD, f) != 1 + HD || std::fseek(f, (D + H) * 4, SEEK_CUR)) return 1;   // bỏ qua x và s
    std::fclose(f);
    struct M { const float *n; const uint8_t *a, *c; }; std::vector<M> m;
    for (int l = 0; l < 40; ++l) for (const char *t : {"attn", "ffn"}) { const std::string p = "blk." + std::to_string(l) + ".hc_" + t; m.push_back({reinterpret_cast<const float *>(g.tensor_ptr(p + "_norm.weight")), g.tensor_ptr(p + "_down_inject.weight"), g.tensor_ptr(p + "_up.weight")}); }
    const float *pr[4] = {r[0], r[1], r[2], r[3]}; float *px[4] = {x[0], x[1], x[2], x[3]}, *ps[4] = {s[0], s[1], s[2], s[3]};
    auto lo = [&](const M &w, int B) { qwen4_hc_mix_batch(pr, B, w.n, w.a, nullptr, w.c, D, H, R, 1e-6f, px, ps, nt); };
    double lech = 0; for (const M &w : m) { lo(w, 4); for (int b = 0; b < 4; ++b) { qwen4_hc_mix(r[b], w.n, w.a, 8, nullptr, 0, w.c, 8, nullptr, 0, D, H, R, 1e-6f, x1, s1, nt); for (int i = 0; i < D; ++i) lech = std::max(lech, double(std::fabs(x[b][i] - x1[i]))); for (int c = 0; c < H; ++c) lech = std::max(lech, double(std::fabs(s[b][c] - s1[c]))); } }
    std::printf("%2d luồng | lệch lớn nhất so với trộn từng token %.1e | ms mỗi token cho 80 lần trộn, lô 1..4:", nt, lech);
    for (int B = 1; B <= 4; ++B) { std::vector<double> t; for (int i = 0; i < 41; ++i) { const double a = gio(); for (const M &w : m) lo(w, B); if (i) t.push_back((gio() - a) / B); } std::sort(t.begin(), t.end()); std::printf(" %.2f", t[20]); }
    std::printf("\n");
}
