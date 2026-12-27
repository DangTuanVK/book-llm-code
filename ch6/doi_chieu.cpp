// Tính phép trộn theo đúng công thức của transformers bằng số thực 64 bit trên trọng số gốc, so với kết quả của engine.
//   doi_chieu THƯ_MỤC_TRỌNG_SỐ_GỐC MẪU.bin MÔ_HÌNH.gguf
#include "qwen25_gguf_tokenizer.hpp"
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>
constexpr int D = 2048, H = 4, HD = 8192, R = 256;
static std::vector<double> doc(const std::string &t) {
    std::vector<double> v; std::FILE *f = std::fopen(t.c_str(), "rb"); if (!f) return v; uint16_t b;
    while (std::fread(&b, 2, 1, f) == 1) { const uint32_t u = uint32_t(b) << 16; float x; std::memcpy(&x, &u, 4); v.push_back(x); } std::fclose(f); return v; }
static double sig(double z) { return 1 / (1 + std::exp(-z)); }
int main(int argc, char **argv) {
    (void)argc; n100::GgufModelFile g; g.open_and_parse(argv[3]); std::FILE *f = std::fopen(argv[2], "rb");
    struct W { std::vector<double> n, a, c, j; }; std::map<int, W> w; struct S { double tx = 0, ex = 0, es = 0, eq = 0, el = 0; int n = 0; }; std::map<int, S> tk;
    int k; std::vector<float> r(HD), x(D), s(H);
    while (std::fread(&k, 4, 1, f) == 1) {
        if (std::fread(r.data(), 4, HD, f) + std::fread(x.data(), 4, D, f) + std::fread(s.data(), 4, H, f) != HD + D + H) return 1;
        const std::string p = std::string(argv[1]) + "/" + std::to_string(k) + ".";
        if (!w.count(k)) {
            w[k] = {doc(p + "hc_norm.bf16"), doc(p + "input_mix_weight_down.bf16"), doc(p + "input_mix_weight_up.bf16"), doc(p + "block_inject_weight.bf16")};
            const std::string t = k == 80 ? "output_hc_norm.weight" : "blk." + std::to_string(k / 2) + (k % 2 ? ".hc_ffn_norm.weight" : ".hc_attn_norm.weight");
            const float *q = reinterpret_cast<const float *>(g.tensor_ptr(t)); double e = 0, mi = 1e9, ma = -1e9; for (int i = 0; i < HD; ++i) { e = std::max(e, std::fabs(q[i] - 1 - w[k].n[i])); mi = std::min(mi, double(q[i])); ma = std::max(ma, double(q[i])); }
            std::printf("k=%d: |gamma GGUF - (1 + w)| lớn nhất %.1e, gamma từ %.3f đến %.3f\n", k, e, mi, ma);
        }
        const W &m = w[k]; std::vector<double> xn(HD), z(R), sr(H);
        for (int c = 0; c < H; ++c) { double t = 0; for (int i = 0; i < D; ++i) t += double(r[c * D + i]) * r[c * D + i]; t = 1 / std::sqrt(t / D + 1e-6); for (int i = 0; i < D; ++i) xn[c * D + i] = r[c * D + i] * t * (1 + m.n[c * D + i]); }
        #pragma omp parallel for
        for (int i = 0; i < R; ++i) { double t = 0; for (int j = 0; j < HD; ++j) t += m.a[std::size_t(i) * HD + j] * xn[j]; t /= H; z[i] = t * sig(t); }
        if (!m.j.empty()) for (int c = 0; c < H; ++c) { double t = 0; for (int j = 0; j < HD; ++j) t += m.j[std::size_t(c) * HD + j] * xn[j]; sr[c] = t / H; }
        S &u = tk[k]; ++u.n; double tx = 0, ex = 0;
        for (int i = 0; i < D; ++i) { double a = 0; for (int c = 0; c < H; ++c) { double t = 0; for (int j = 0; j < R; ++j) t += m.c[std::size_t(c * D + i) * R + j] * z[j]; a += sig(t) * xn[c * D + i]; } a /= H; tx += a * a; ex += (a - x[i]) * (a - x[i]); }
        u.tx += tx; u.ex += ex; for (int c = 0; c < H; ++c) u.el = std::max(u.el, std::fabs(2 * sig(sr[c]) - 2 * sig(s[c])));
    }
    for (auto &[i, u] : tk) std::printf("k=%d, %d token: SNR của x %.2f dB, lệch lớn nhất của lambda %.4f\n", i, u.n, 10 * std::log10(u.tx / u.ex), i == 80 ? 0.0 : u.el);
}
