// Thống kê chuyên gia và Engram, và cross-entropy khi thay từng phần.
//   theo_doi MÔ_HÌNH ENGRAM VĂN_BẢN NHÃN TIỀN_TỐ KIỂU...
// VĂN_BẢN: mỗi dòng "nhãn<TAB>nội dung", chỉ dùng các dòng có NHÃN; N token đầu của mỗi dòng (biến N, mặc định 256).
// Kiểu đầu tiên phải là "goc": ghi TIỀN_TỐ.moe (mỗi token, mỗi tầng), TIỀN_TỐ.eng (mỗi token), TIỀN_TỐ.x (vector trước lớp đầu ra), TIỀN_TỐ.tok, TIỀN_TỐ.xm (đầu vào của bộ định tuyến ở tầng 3 và 23).
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <fstream>
#include <random>
using namespace n100;
constexpr int D = 2048, H = 4, E = 256, T = 40;
struct TB { double n = 0, s = 0, ss = 0; void them(double v) { ++n; s += v; ss += v * v; } double tb() const { return n ? s / n : 0; } double sd() const { return std::sqrt(std::max(0.0, ss / n - tb() * tb())); } };
struct GhiMoe { int16_t e[8]; float w[8], khoi, chung, r_chung, r_dinh_tuyen; int16_t e32[8]; };      // e32: tám chuyên gia khi bộ định tuyến tính bằng FP32
struct GhiEng { int32_t hang[16]; float s[H], a[H], r_nhanh[H], r_chen[H]; };
static double rms(const float *a, int n) { double s = 0; for (int i = 0; i < n; ++i) s += double(a[i]) * a[i]; return std::sqrt(s / n); }
int main(int argc, char **argv) {
    const int N = std::getenv("N") ? std::atoi(std::getenv("N")) : 256, NT = std::getenv("NT") ? std::atoi(std::getenv("NT")) : 24;
    GgufModelFile g; g.open_and_parse(argv[1]); static Qwen4MoeRuntime rt; rt.load_native(g, argv[2], NT, 2048); rt.use_1bit_lm_head = false;
    std::vector<std::vector<int32_t>> vb; { std::ifstream f(argv[3]); std::string d; while (std::getline(f, d)) { const auto t = d.find('\t'); if (d.substr(0, t) != argv[4]) continue; auto m = g.encode(d.substr(t + 1)); if (int(m.size()) > N) m.resize(N); vb.push_back(m); } }
    const std::string tt = argv[5]; std::vector<const float *> R(T); for (int l = 0; l < T; ++l) R[l] = reinterpret_cast<const float *>(g.tensor_ptr("blk." + std::to_string(l) + ".ffn_gate_inp.weight"));
    std::vector<std::array<int, E>> dem(T); for (auto &x : dem) x.fill(0); std::vector<std::array<int, 8>> tinh(T); const std::vector<float> chap(rt.layers[1].ple_conv1d.data(), rt.layers[1].ple_conv1d.data() + rt.layers[1].ple_conv1d.size());
    double a_tb[H] = {}; std::vector<double> goc;
    for (int a = 6; a < argc; ++a) {
        const std::string t = argv[a]; const bool g0 = t == "goc"; std::mt19937 ng(5); khi_moe = nullptr; khi_chung = khi_ra = nullptr; khi_hang = nullptr; khi_nhung = nullptr; khi_chen_xong = nullptr; khi_alpha = nullptr; rt.engram_enabled = t != "eng_tat";
        std::copy(chap.begin(), chap.end(), rt.layers[1].ple_conv1d.data()); if (t == "eng_khong_chap") std::fill_n(rt.layers[1].ple_conv1d.data(), chap.size(), 0.f);
        std::FILE *fm = nullptr, *fe = nullptr, *fx = nullptr, *ft = nullptr, *fr = nullptr; static GhiMoe gm[T]; static GhiEng ge; static float truoc[H * D], chung[D]; static TB ta[H];
        if (g0) { fm = std::fopen((tt + ".moe").c_str(), "wb"); fe = std::fopen((tt + ".eng").c_str(), "wb"); fx = std::fopen((tt + ".x").c_str(), "wb"); ft = std::fopen((tt + ".tok").c_str(), "wb"); fr = std::fopen((tt + ".xm").c_str(), "wb");
            khi_moe = [&](const LanMoe &m) { GhiMoe &q = gm[m.l]; double k = 0; for (int i = 0; i < 8; ++i) { q.e[i] = int16_t(m.chon[i]); q.w[i] = m.w[i]; k += m.e[m.chon[i]] / m.tong; ++dem[m.l][m.chon[i]]; } q.khoi = float(k); q.chung = *m.chung;
                std::pair<float, int> p[E];
                #pragma omp parallel for num_threads(8)
                for (int e = 0; e < E; ++e) { __m512 s = _mm512_setzero_ps(); for (int i = 0; i < D; i += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(R[m.l] + std::size_t(e) * D + i), _mm512_loadu_ps(m.x + i), s); p[e] = {_mm512_reduce_add_ps(s), e}; }
                std::partial_sort(p, p + 8, p + E, std::greater<>()); for (int i = 0; i < 8; ++i) q.e32[i] = int16_t(p[i].second); if (m.l == 3 || m.l == 23) std::fwrite(m.x, 4, D, fr); };
            khi_chung = [&](int l, const float *v) { gm[l].r_chung = float(rms(v, D)); std::copy(v, v + D, chung); };
            khi_ra = [&](int l, const float *v) { double s = 0; for (int i = 0; i < D; ++i) s += double(v[i] - chung[i]) * (v[i] - chung[i]); gm[l].r_dinh_tuyen = float(std::sqrt(s / D)); };
            khi_hang = [&](int32_t *h) { std::copy(h, h + 16, ge.hang); }; khi_nhung = [&](float *, const float *r) { std::copy(r, r + H * D, truoc); }; khi_alpha = [&](int c, float s, float &x) { ge.s[c] = s; ge.a[c] = x; ta[c].them(x); };
            khi_chen_xong = [&](const float *r) { static float v[D]; for (int c = 0; c < H; ++c) { for (int i = 0; i < D; ++i) v[i] = r[c * D + i] - truoc[c * D + i]; ge.r_nhanh[c] = float(rms(truoc + c * D, D)); ge.r_chen[c] = float(rms(v, D)); } }; }
        else if (t[0] == 'k' && std::isdigit(t[1])) { const int k = t[1] - '0'; khi_moe = [k](const LanMoe &m) { float s = 0; for (int i = 0; i < k; ++i) s += m.w[i]; for (int i = 0; i < 8; ++i) m.w[i] = i < k ? m.w[i] / s : 0; }; }
        else if (t == "deu") khi_moe = [](const LanMoe &m) { std::fill(m.w, m.w + 8, 0.125f); };
        else if (t == "khong_chung") khi_moe = [](const LanMoe &m) { *m.chung = 0; };
        else if (t == "chi_chung") khi_moe = [](const LanMoe &m) { std::fill(m.w, m.w + 8, 0.f); };
        else if (t == "ngau_nhien") khi_moe = [&](const LanMoe &m) { for (int i = 0; i < 8; ++i) m.chon[i] = int(ng() % E); };
        else if (t == "tinh") khi_moe = [&](const LanMoe &m) { std::copy(tinh[m.l].begin(), tinh[m.l].end(), m.chon); };       // tám chuyên gia hay dùng nhất của tầng, cho mọi token
        else if (t == "hang_9_16") khi_moe = [](const LanMoe &m) { std::pair<float, int> p[E]; for (int e = 0; e < E; ++e) p[e] = {m.e[e], e}; std::partial_sort(p, p + 16, p + E, std::greater<>()); float s = 0; for (int i = 0; i < 8; ++i) s += p[8 + i].first; for (int i = 0; i < 8; ++i) { m.chon[i] = p[8 + i].second; m.w[i] = p[8 + i].first / s; } };
        else if (t == "tuyen_fp32") khi_moe = [&](const LanMoe &m) { std::pair<float, int> p[E]; float mx = -1e30f; double z = 0;
            #pragma omp parallel for num_threads(8)
            for (int e = 0; e < E; ++e) { __m512 s = _mm512_setzero_ps(); for (int i = 0; i < D; i += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(R[m.l] + std::size_t(e) * D + i), _mm512_loadu_ps(m.x + i), s); p[e] = {_mm512_reduce_add_ps(s), e}; }
            std::partial_sort(p, p + 8, p + E, std::greater<>()); mx = p[0].first; for (int i = 0; i < 8; ++i) z += std::exp(p[i].first - mx); for (int i = 0; i < 8; ++i) { m.chon[i] = p[i].second; m.w[i] = float(std::exp(p[i].first - mx) / z); } };
        else if (t == "eng_hang_khac") khi_hang = [&](int32_t *h) { for (int i = 0; i < 16; ++i) h[i] = i * 10000000 + int32_t(ng() % 10000000u); };        // hàng ngẫu nhiên
        else if (t == "eng_chi_2") khi_nhung = [](float *v, const float *) { std::fill(v + 1024, v + 2048, 0.f); };
        else if (t == "eng_chi_3") khi_nhung = [](float *v, const float *) { std::fill(v, v + 1024, 0.f); };
        else if (t == "eng_alpha_1") khi_alpha = [](int, float, float &x) { x = 1; };
        else if (t == "eng_alpha_tb") khi_alpha = [&](int c, float, float &x) { x = float(a_tb[c]); };
        std::vector<double> ce;
        for (auto &m : vb) { rt.reset_state(); for (int i = 0; i + 1 < int(m.size()); ++i) { rt.forward_token(m[i], i, true); const float *l = rt.logits.data(); float mx = l[0]; for (int v = 1; v < rt.vocab_size; ++v) mx = std::max(mx, l[v]); double z = 0;
                #pragma omp parallel for reduction(+ : z) num_threads(8)
                for (int v = 0; v < rt.vocab_size; ++v) z += std::exp(double(l[v] - mx));
                ce.push_back(std::log(z) + mx - l[m[i + 1]]); if (g0) { std::fwrite(gm, sizeof gm, 1, fm); std::fwrite(&ge, sizeof ge, 1, fe); std::fwrite(rt.mixed_x.data(), 4, D, fx); const int32_t u[2] = {m[i], m[i + 1]}; std::fwrite(u, 4, 2, ft); } } }
        if (g0) { for (std::FILE *f : {fm, fe, fx, ft, fr}) std::fclose(f); goc = ce; for (int c = 0; c < H; ++c) a_tb[c] = ta[c].tb(); for (int l = 0; l < T; ++l) { std::array<int, E> o; for (int e = 0; e < E; ++e) o[e] = e; std::sort(o.begin(), o.end(), [&](int x, int y) { return dem[l][x] > dem[l][y]; }); std::copy(o.begin(), o.begin() + 8, tinh[l].begin()); } }
        std::FILE *fc = std::fopen((tt + ".ce." + t).c_str(), "wb"); std::fwrite(ce.data(), 8, ce.size(), fc); std::fclose(fc);
        TB x, d; for (std::size_t i = 0; i < ce.size(); ++i) x.them(ce[i]), d.them(ce[i] - goc[i]);
        std::printf("%-15s %s %5zu token CE %.4f (%+.4f ± %.4f)\n", t.c_str(), argv[4], ce.size(), x.tb(), d.tb(), d.sd() / std::sqrt(d.n)); std::fflush(stdout);
    }
}
