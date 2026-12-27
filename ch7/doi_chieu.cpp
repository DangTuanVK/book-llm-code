// Tính Gated DeltaNet theo đúng công thức của transformers bằng số thực 64 bit trên trọng số gốc, so với đầu ra o của engine.
//   doi_chieu THƯ_MỤC_TRỌNG_SỐ_GỐC MẪU.bin
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
constexpr int D = 2048, KH = 16, VH = 32, DH = 128, C = 8192; using V = std::vector<double>;
static V doc(const std::string &t) { V v; std::FILE *f = std::fopen(t.c_str(), "rb"); if (!f) { std::printf("thiếu %s\n", t.c_str()); std::exit(1); } uint16_t b; while (std::fread(&b, 2, 1, f) == 1) { const uint32_t u = uint32_t(b) << 16; float x; std::memcpy(&x, &u, 4); v.push_back(x); } std::fclose(f); return v; }
static double sig(double z) { return 1 / (1 + std::exp(-z)); }
struct Tang { V qkv, z, a, b, conv, norm, A, dt, S = V(VH * DH * DH), cs = V(3 * C); double t = 0, e = 0, e2 = 0; int n = 0; };
int main(int, char **argv) {
    std::map<int, Tang> m; std::FILE *f = std::fopen(argv[2], "rb"); int kk[2]; std::vector<float> x(D), o(VH * DH);
    while (std::fread(kk, 4, 2, f) == 2) {
        if (std::fread(x.data(), 4, D, f) + std::fread(o.data(), 4, o.size(), f) != D + o.size()) return 1;
        const std::string p = std::string(argv[1]) + "/" + std::to_string(kk[0]) + "."; auto w = [&](const char *t) { return doc(p + t + ".bf16"); };
        if (!m.count(kk[0])) { Tang &t = m[kk[0]]; t.qkv = w("in_proj_qkv"); t.z = w("in_proj_z"); t.a = w("in_proj_a"); t.b = w("in_proj_b"); t.conv = w("conv1d"); t.norm = w("norm"); t.A = w("A_log"); t.dt = w("dt_bias"); }
        Tang &t = m[kk[0]]; auto nhan = [&](const V &W) { const int M = int(W.size() / D); V y(M);
            #pragma omp parallel for
            for (int i = 0; i < M; ++i) { double s = 0; for (int j = 0; j < D; ++j) s += W[std::size_t(i) * D + j] * x[j]; y[i] = s; } return y; };
        V u = nhan(t.qkv), z = nhan(t.z), a = nhan(t.a), b = nhan(t.b);
        for (int c = 0; c < C; ++c) { const double s = t.conv[c * 4] * t.cs[c] + t.conv[c * 4 + 1] * t.cs[C + c] + t.conv[c * 4 + 2] * t.cs[2 * C + c] + t.conv[c * 4 + 3] * u[c]; t.cs[c] = t.cs[C + c]; t.cs[C + c] = t.cs[2 * C + c]; t.cs[2 * C + c] = u[c]; u[c] = s * sig(s); }
        for (int h = 0; h < 2 * KH; ++h) { double s = 1e-6; for (int i = 0; i < DH; ++i) s += u[h * DH + i] * u[h * DH + i]; s = 1 / std::sqrt(s) / (h < KH ? std::sqrt(double(DH)) : 1); for (int i = 0; i < DH; ++i) u[h * DH + i] *= s; }
        ++t.n; double e = 0, e2 = 0, tt = 0;
        #pragma omp parallel for reduction(+ : e, e2, tt)
        for (int v = 0; v < VH; ++v) {      // đầu V thứ v dùng đầu Q/K thứ v / 2 (repeat_interleave)
            const double *q = &u[(v / 2) * DH], *k = &u[(KH + v / 2) * DH], *vv = &u[2 * KH * DH + v * DH], be = sig(b[v]), la = std::exp(-std::exp(t.A[v]) * std::log1p(std::exp(a[v] + t.dt[v]))); double *S = &t.S[std::size_t(v) * DH * DH]; V y(DH);
            for (int r = 0; r < DH; ++r) { double s = 0; for (int c = 0; c < DH; ++c) { S[r * DH + c] *= la; s += S[r * DH + c] * k[c]; } s = be * (vv[r] - s); for (int c = 0; c < DH; ++c) { S[r * DH + c] += s * k[c]; y[r] += S[r * DH + c] * q[c]; } }
            double s = 0; for (double g : y) s += g * g; s = 1 / std::sqrt(s / DH + 1e-6);
            const int gg = (v % 2) * KH + v / 2;      // vị trí của đầu này trong GGUF
            for (int r = 0; r < DH; ++r) { const double g = y[r] * s * t.norm[r] * sig(z[v * DH + r]); tt += g * g; e += (g - o[gg * DH + r]) * (g - o[gg * DH + r]); e2 += (g - o[v * DH + r]) * (g - o[v * DH + r]); }
        }
        t.t += tt; t.e += e; t.e2 += e2;
    }
    for (auto &[l, t] : m) std::printf("tầng %d, %d token: SNR của o %.2f dB; nếu không đổi thứ tự đầu V: %.2f dB\n", l, t.n, 10 * std::log10(t.t / t.e), 10 * std::log10(t.t / t.e2));
}
