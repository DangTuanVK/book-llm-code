// Theo dõi bốn nhánh dư qua 40 tầng, và đo cross-entropy khi tắt hoặc thay từng phần của Gated Residual.
//   theo_doi MÔ_HÌNH ENGRAM ghi  VĂN_BẢN TRUNG_BÌNH.bin [MẪU.bin]   thống kê; ghi trung bình của cổng và lambda
//   theo_doi MÔ_HÌNH ENGRAM tat  VĂN_BẢN TRUNG_BÌNH.bin KIỂU...     cross-entropy với từng kiểu thay thế
// VĂN_BẢN: mỗi dòng một đoạn, "nhãn<TAB>nội dung"; chỉ dùng N token đầu (biến môi trường N, mặc định 256).
#include "chen_mix.hpp"
#include <cstdio>
#include <fstream>
#include <map>
using namespace n100;
constexpr int D = 2048, H = 4, K = 81;
static double cham(const float *a, const float *b, int n) { double s = 0; for (int i = 0; i < n; ++i) s += double(a[i]) * b[i]; return s; }
static double rms(const float *a, int n) { return std::sqrt(cham(a, a, n) / n); }
struct TB { double n = 0, s = 0, ss = 0; void them(double v) { ++n; s += v; ss += v * v; } double tb() const { return s / n; } double sd() const { return std::sqrt(std::max(0.0, ss / n - tb() * tb())); } };
int main(int argc, char **argv) {
    const std::string viec = argv[3]; const int N = std::getenv("N") ? std::atoi(std::getenv("N")) : 256, NT = std::getenv("NT") ? std::atoi(std::getenv("NT")) : 24;
    GgufModelFile g; g.open_and_parse(argv[1]);
    static Qwen4MoeRuntime rt; rt.load_native(g, argv[2], NT, 2048); rt.use_1bit_lm_head = false;
    std::vector<std::pair<std::string, std::vector<int32_t>>> vb; std::string dong; std::ifstream f(argv[4]);
    while (std::getline(f, dong)) { const auto t = dong.find('\t'); auto m = g.encode(dong.substr(t + 1)); if (int(m.size()) > N) m.resize(N); vb.push_back({dong.substr(0, t), m}); }
    // chạy mọi đoạn, trả về -log p của từng token kể từ vị trí 1
    auto chay = [&](std::vector<std::vector<double>> &ce, bool can_logit) {
        ce.clear(); dem_k = 0;
        for (auto &[ten, m] : vb) {
            rt.reset_state(); ce.emplace_back();
            for (int i = 0; i + (can_logit ? 1 : 0) < int(m.size()); ++i) {
                dem_k = 0; rt.forward_token(m[i], i, true);
                if (!can_logit) continue;
                const float *l = rt.logits.data(); float mx = l[0]; for (int v = 1; v < rt.vocab_size; ++v) mx = std::max(mx, l[v]);
                double z = 0; for (int v = 0; v < rt.vocab_size; ++v) z += std::exp(double(l[v] - mx));
                ce.back().push_back(std::log(z) + mx - l[m[i + 1]]);
            }
        }
    };
    std::vector<std::vector<double>> ce; std::vector<float> gtb(K * H * D), stb(K * H);
    if (viec == "ghi") {
        static TB r[K][H], cosn[K], chung[K], lam[K][H], cong[K][H], phan[K][H], rx[K], ry[K], ti[K][H], sc[K][H], dcong[K]; std::vector<double> gs(K * H * D), gss(K * H * D); double n = 0;
        std::FILE *mau = argc > 6 ? std::fopen(argv[6], "wb") : nullptr; const std::vector<int> chon{0, 1, 39, 40, 79, 80}; int tok = 0;
        khi_xong = [&](LanTron &l) {
            const int k = l.k; if (k == 0) { ++n; ++tok; }
            double tong = 0, nh[H]; std::vector<float> tb(D, 0.f), v(D);
            for (int c = 0; c < H; ++c) { nh[c] = cham(l.R + c * D, l.R + c * D, D); tong += nh[c]; r[k][c].them(std::sqrt(nh[c] / D)); for (int i = 0; i < D; ++i) tb[i] += 0.25f * l.R[c * D + i]; }
            chung[k].them(4 * cham(tb.data(), tb.data(), D) / tong);
            for (int a = 0; a < H; ++a) for (int b = a + 1; b < H; ++b) cosn[k].them(cham(l.R + a * D, l.R + b * D, D) / std::sqrt(nh[a] * nh[b]));
            const double xx = cham(l.x, l.x, D);
            for (int c = 0; c < H; ++c) {   // phần của nhánh c trong x: hình chiếu của (cổng ⊙ nhánh)/4 lên x, tổng bốn phần bằng 1
                double sg = 0; for (int i = 0; i < D; ++i) { v[i] = 0.25f * l.gate[c * D + i] * l.xn[c * D + i]; sg += l.gate[c * D + i]; }
                cong[k][c].them(sg / D); phan[k][c].them(cham(v.data(), l.x, D) / xx);
                if (l.s) { lam[k][c].them(2 * q4_sigmoid(l.s[c])); sc[k][c].them(l.s[c]); }
            }
            rx[k].them(std::sqrt(xx / D));
            for (int i = 0; i < H * D; ++i) { gs[std::size_t(k) * H * D + i] += l.gate[i]; gss[std::size_t(k) * H * D + i] += double(l.gate[i]) * l.gate[i]; }
            if (mau && tok <= 40 && std::find(chon.begin(), chon.end(), k) != chon.end()) {
                const int kk = k; const float o[4] = {}; std::fwrite(&kk, 4, 1, mau); std::fwrite(l.R, 4, H * D, mau); std::fwrite(l.x, 4, D, mau); std::fwrite(l.s ? l.s : o, 4, H, mau); }
        };
        khi_chen = [&](int k, const float *R, const float *y, const float *s) {
            ry[k].them(rms(y, D)); for (int c = 0; c < H; ++c) ti[k][c].them(2 * q4_sigmoid(s[c]) * rms(y, D) / rms(R + c * D, D)); };
        chay(ce, false);
        std::printf("# %d đoạn, %.0f token\n# k tầng khối | rms R[0..3] | cos chung | rms_x rms_y | cổng TB x4 | phần trong x x4 | lambda TB x4 | sd lambda theo token x4 | |lambda y|/|R| x4 | sd cổng theo token | sd cổng theo chiều\n", int(vb.size()), n);
        for (int k = 0; k < K; ++k) {
            std::printf("%d %d %s |", k, k / 2, k == 80 ? "cuoi" : k % 2 ? "moe" : (k / 2) % 4 == 3 ? "qsa" : "dn");
            auto in = [&](TB *t, const char *kieu = " %.4f") { for (int c = 0; c < H; ++c) std::printf(kieu, k < 80 || t[c].n ? t[c].tb() : 0.0); std::printf(" |"); };
            in(r[k]); std::printf(" %.4f %.4f | %.4f %.4f |", cosn[k].tb(), chung[k].tb(), rx[k].tb(), k < 80 ? ry[k].tb() : 0); in(cong[k]); in(phan[k]); in(lam[k]);
            for (int c = 0; c < H; ++c) std::printf(" %.4f", k < 80 ? lam[k][c].sd() : 0); std::printf(" |"); in(ti[k]);
            double vt = 0, m = 0, mm = 0; for (int i = 0; i < H * D; ++i) { const double a = gs[std::size_t(k) * H * D + i] / n, b = gss[std::size_t(k) * H * D + i] / n; vt += std::max(0.0, b - a * a); m += a; mm += a * a; gtb[std::size_t(k) * H * D + i] = float(a); }
            m /= H * D; std::printf(" %.4f | %.4f\n", std::sqrt(vt / (H * D)), std::sqrt(mm / (H * D) - m * m));
            for (int c = 0; c < H; ++c) stb[k * H + c] = k < 80 ? float(sc[k][c].tb()) : 0.f;
        }
        std::FILE *o = std::fopen(argv[5], "wb"); std::fwrite(gtb.data(), 4, gtb.size(), o); std::fwrite(stb.data(), 4, stb.size(), o); std::fclose(o); if (mau) std::fclose(mau);
        return 0;
    }
    std::FILE *o = std::fopen(argv[5], "rb"); if (std::fread(gtb.data(), 4, gtb.size(), o) + std::fread(stb.data(), 4, stb.size(), o) != gtb.size() + stb.size()) return 1; std::fclose(o);
    std::vector<double> goc; static float tam[H * D];
    for (int a = 6; a < argc; ++a) {
        const std::string t = argv[a]; dung_goc = t == "goc"; khi_co_cong = nullptr; doi_R = nullptr;
        const bool l1 = t == "lambda_1", lt = t == "lambda_tinh" || t == "tinh", ct = t == "cong_tinh" || t == "tinh"; const int bo = t.rfind("bo_nhanh_", 0) == 0 ? t.back() - '0' : -1;
        if (t == "trung_binh") doi_R = [&](const float *R) { for (int i = 0; i < D; ++i) { const float v = 0.25f * (R[i] + R[D + i] + R[2 * D + i] + R[3 * D + i]); for (int c = 0; c < H; ++c) tam[c * D + i] = v; } return static_cast<const float *>(tam); };
        khi_co_cong = [&, l1, lt, ct, bo, t](LanTron &l) {
            const float *gm = gtb.data() + std::size_t(l.k) * H * D;
            if (l.s && l1) for (int c = 0; c < H; ++c) l.s[c] = 0;
            if (l.s && lt) for (int c = 0; c < H; ++c) l.s[c] = stb[l.k * H + c];
            if (ct) std::copy(gm, gm + H * D, l.gate);
            if (t == "cong_nhanh") for (int c = 0; c < H; ++c) { double m = 0; for (int i = 0; i < D; ++i) m += gm[c * D + i]; std::fill(l.gate + c * D, l.gate + (c + 1) * D, float(m / D)); }
            if (bo >= 0) std::fill(l.gate + bo * D, l.gate + (bo + 1) * D, 0.f);
        };
        chay(ce, true); std::vector<double> x; std::map<std::string, TB> nhan;
        for (std::size_t j = 0; j < vb.size(); ++j) for (double v : ce[j]) { x.push_back(v); nhan[vb[j].first].them(v); }
        if (goc.empty()) goc = x;
        TB m, dd; for (std::size_t i = 0; i < x.size(); ++i) { m.them(x[i]); dd.them(x[i] - goc[i]); }
        std::printf("%-12s %5zu token  CE %.4f  đổi %+.4f ± %.4f ", t.c_str(), x.size(), m.tb(), dd.tb(), dd.sd() / std::sqrt(dd.n));
        for (auto &[ten, q] : nhan) std::printf(" %s %.4f", ten.c_str(), q.tb()); std::printf("\n"); std::fflush(stdout);
    }
}
