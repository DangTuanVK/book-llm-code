// Đo mất mát khi nén từng loại ma trận, so logit với nhánh --native trên cùng chuỗi token cho trước.
// Dùng: do_nen MÔ_HÌNH ENGRAM VĂN_BẢN.tsv HIỆU_CHỈNH.txt NHÃN SỐ_TOKEN VIỆC CẤU_HÌNH...   VIỆC: ce | snr | trangthai
// CẤU_HÌNH: tên:k0,k1,k2,k3,k4,k5[/hc][/bia][/thang (không xoay)][/xdung][/sN]   (sN: bộ hệ số làm trơn N)
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
using namespace n100;
static int nt;
struct Do { double ce, kl; int top1; };
static double logz(const float *l, int V, float &mx) { mx = *std::max_element(l, l + V); double z = 0; const float m = mx;
    #pragma omp parallel for reduction(+ : z) num_threads(nt)
    for (int v = 0; v < V; ++v) z += std::exp(double(l[v] - m)); return std::log(z) + mx; }
static Do so(const float *p, const float *q, int V, int tiep) { float a, b; const double zp = logz(p, V, a), zq = logz(q, V, b); double kl = 0;
    #pragma omp parallel for reduction(+ : kl) num_threads(nt)
    for (int v = 0; v < V; ++v) { const double lp = p[v] - zp; kl += std::exp(lp) * (lp - (q[v] - zq)); }
    return {zq - q[tiep], kl, std::max_element(p, p + V) - p == std::max_element(q, q + V) - q}; }
static std::pair<std::string, nen::CauHinh> doc(std::string x) { nen::CauHinh c; const auto i = x.find(':'); std::string t = x.substr(0, i); std::stringstream f(x.substr(i + 1)); std::string p; bool dau = true;
    while (std::getline(f, p, '/')) { if (dau) { std::stringstream g(p); std::string k; for (int j = 0; std::getline(g, k, ','); ++j) c.kieu[j] = std::stoi(k); dau = false; } else if (p == "hc") c.hc4 = true; else if (p == "bia") c.bia = true; else if (p == "thang") c.xoay = false; else if (p == "xdung") c.x_dung = true; else if (p[0] == 's') c.bo_s = std::stoi(p.substr(1)); else throw std::runtime_error(p); } return {t, c}; }
static Qwen4MoeRuntime rt, rn;
struct Chup { std::vector<uint8_t> a, b; std::vector<float> c; void luu(Qwen4MoeRuntime &r) { a.assign((uint8_t *)r.dn_state.data(), (uint8_t *)r.dn_state.data() + r.dn_state.byte_size()); b.assign((uint8_t *)r.dn_conv_state.data(), (uint8_t *)r.dn_conv_state.data() + r.dn_conv_state.byte_size()); c.assign(r.ple_conv_state.begin(), r.ple_conv_state.end()); }
    void tra(Qwen4MoeRuntime &r) { std::memcpy(r.dn_state.data(), a.data(), a.size()); std::memcpy(r.dn_conv_state.data(), b.data(), b.size()); std::copy(c.begin(), c.end(), r.ple_conv_state.begin()); } };
// Hệ số làm trơn. x: thống kê kích hoạt; ma trận trọng số đại diện của từng lớp. rms: dùng căn trung bình bình phương thay cho cực đại.
static void tinh_s(int bo, bool rms, float al, bool kep) {
    for (int l = 0; l < 40; ++l) for (int p = 0; p < nen::SO_LOP; ++p) { const auto &L = rt.layers[l]; struct W { const uint8_t *w; uint32_t t; int M; std::size_t rb; }; std::vector<W> ds; const int K = nen::COT[p];
        if (p == nen::VAO) { if (L.is_full_attn) ds = {{L.attn_q, L.t_q, 8192, 0}}; else ds = {{L.attn_qkv_gate, L.t_qkv_gate, 12288, 0}}; } else if (p == nen::RA) { if (L.is_full_attn) ds = {{L.attn_o, L.t_o, 2048, 0}}; else ds = {{L.ssm_out, L.t_ssm_out, 2048, 0}}; }
        else if (p == nen::CHUNG_D) ds = {{L.sh_d, L.t_sh_d, 2048, 0}}; else if (p == nen::CG_D) for (int e = 0; e < 256; e += 16) ds.push_back({L.exps_d + e * L.exp_d_stride, L.t_exps_d, 2048, 0}); else for (int e = 0; e < 256; e += 16) ds.push_back({L.exps_g + e * L.exp_g_stride, L.t_exps_g, 512, 0});
        std::vector<double> bp(K); std::vector<float> mx(K, 1e-5f), h(K); long n = 0; const int buoc = ds.size() > 1 ? 16 : std::max(1, ds[0].M / 256);
        for (auto &w : ds) { const std::size_t rb = ggml_row_bytes(w.t, K); for (int r = 0; r < w.M; r += (ds.size() > 1 ? std::max(1, w.M / 32) : buoc)) { dequant_row_ggml(w.w + r * rb, w.t, h.data(), K); ++n; for (int k = 0; k < K; ++k) { bp[k] += double(h[k]) * h[k]; mx[k] = std::max(mx[k], std::fabs(h[k])); } } }
        // engine dùng cùng một bộ hệ số cho cổng + nội dung của mọi chuyên gia trong tầng, kể cả chuyên gia dùng chung
        const auto &c = nen::tk[p == nen::CHUNG_GU ? int(nen::CG_GU) : p][l]; auto &s = nen::s[bo][p][l], &si = nen::si[bo][p][l]; s.resize(K); si.resize(K); double tb = 0; if (rms) for (int k = 0; k < K; ++k) tb += c.bp[k] / c.n / K;
        for (int k = 0; k < K; ++k) { const float ax = rms ? float(std::sqrt(c.bp[k] / c.n + 1e-4 * tb)) : std::max(c.max[k], 1e-4f), aw = rms ? float(std::sqrt(bp[k] / n) + 1e-9) : std::max(mx[k], 1e-4f); float v = std::pow(ax, al) / std::pow(aw, 1 - al); if (kep) v = std::clamp(v, 0.05f, 20.0f); s[k] = v; si[k] = 1 / v; } } }
static void hieu_chinh(const std::vector<int32_t> &m) { for (auto &a : nen::tk) for (auto &b : a) b = {}; nen::bat = false; nen::ghi = true; rt.reset_state(); for (std::size_t i = 0; i < m.size(); ++i) rt.forward_token(m[i], int(i), false); nen::ghi = false; rt.reset_state(); }
int main(int c, char **a) {
    nt = omp_get_max_threads(); GgufModelFile g; g.open_and_parse(a[1]); const int N = std::atoi(a[6]); const std::string viec = a[7]; rt.load_native(g, a[2], nt, 2048); rt.use_1bit_lm_head = false; if (viec == "trangthai") { rn.load_native(g, a[2], nt, 2048); rn.use_1bit_lm_head = false; }
    std::vector<std::vector<int32_t>> vb; { std::ifstream f(a[3]); std::string d; while (std::getline(f, d)) { const auto t = d.find('\t'); if (d.substr(0, t) != a[5]) continue; auto m = g.encode(d.substr(t + 1)); if (int(m.size()) > N + 1) m.resize(N + 1); vb.push_back(m); } }
    std::vector<std::pair<std::string, nen::CauHinh>> cs; for (int i = 8; i < c; ++i) cs.push_back(doc(a[i]));
    { auto m = g.encode("<|im_start|>user\nStolica województwa świętokrzyskiego to Kielce. Ile wynosi liczba pi z dokładnością do 10 miejsc po przecinku? W autobusie jedzie 12 pasażerów, wysiadają 4 osoby, wsiada 3 pasażerów. Write C++20 SPSC ring buffer.<|im_end|>\n<|im_start|>assistant\n<think></think>Liczba pi wynosi 3,1415926536. Krok po kroku: 12 - 4 + 3 = 11 osób."); if (m.size() > 64) m.resize(64); hieu_chinh(m); tinh_s(1, false, 0.8f, true); tinh_s(5, false, 0.5f, true);
      std::ifstream f(a[4]); std::string d((std::istreambuf_iterator<char>(f)), {}); m = g.encode(d); if (m.size() > 1024) m.resize(1024); hieu_chinh(m); tinh_s(2, true, 0.5f, false); tinh_s(3, false, 0.8f, true); tinh_s(4, true, 0.8f, false); tinh_s(6, true, 0.25f, false); }
    { using L0 = std::remove_reference_t<decltype(rt.layers[0])>; auto q4 = [&](Qwen4MoeRuntime &r) { for (auto &L : r.layers) { auto d = [&](const uint8_t *w, uint32_t t, int M, int K, std::vector<uint8_t> &o) { o.resize(std::size_t(M) * (K / 32) * Q4_0_BLOCK_BYTES); convert_ggml_mat_to_q4_0(w, t, M, K, o.data(), nt); }; const int D = Qwen4MoeRuntime::HC_DIM, R = Qwen4MoeRuntime::HC_LR, H = Qwen4MoeRuntime::HC_MULT; d(L.hc_attn_down_inj, L.t_hc_adi, R + H, D, L.hc_attn_down_inj_ram); d(L.hc_attn_up, L.t_hc_au, D, R, L.hc_attn_up_ram); d(L.hc_ffn_down_inj, L.t_hc_fdi, R + H, D, L.hc_ffn_down_inj_ram); d(L.hc_ffn_up, L.t_hc_fu, D, R, L.hc_ffn_up_ram); } }; q4(rt); if (viec == "trangthai") q4(rn); (void)sizeof(L0); }
    const int V = rt.vocab_size; std::printf("# %s, %zu văn bản, tối đa %d vị trí, %d luồng\n", a[5], vb.size(), N, nt);
    if (viec == "snr") { for (auto &[t, h] : cs) { nen::ch = h; nen::bat = nen::do_loi = true; std::memset(nen::loi, 0, sizeof nen::loi); std::memset(nen::tin, 0, sizeof nen::tin); for (auto &m : vb) { rt.reset_state(); for (int i = 0; i < std::min<int>(N, m.size()); ++i) rt.forward_token(m[i], i, false); }
            for (int p = 0; p < nen::SO_LOP; ++p) { double e = 0, n = 0; for (int l = 0; l < 40; ++l) { e += nen::loi[p][l]; n += nen::tin[p][l]; } if (n) std::printf("%s | %s | SNR %.2f dB | theo tầng", t.c_str(), nen::TEN[p], -10 * std::log10(e / n)); if (n) for (int l = 0; l < 40; ++l) std::printf(" %.1f", -10 * std::log10(nen::loi[p][l] / nen::tin[p][l])); if (n) std::puts(""); } std::fflush(stdout); nen::kho.clear(); } return 0; }
    if (viec == "trangthai") { Chup k; for (auto &[t, h] : cs) for (auto &m : vb) { nen::ch = h; rt.reset_state(); rn.reset_state(); std::vector<float> goc(V);
            for (int i = 0; i + 1 < int(m.size()); ++i) { k.luu(rn); nen::bat = true; rn.forward_token(m[i], i, true); std::vector<float> b(rn.logits.data(), rn.logits.data() + V); k.tra(rn); nen::bat = false; rn.forward_token(m[i], i, true); goc.assign(rn.logits.data(), rn.logits.data() + V);
                k.luu(rt); rt.forward_token(m[i], i, true); std::vector<float> d(rt.logits.data(), rt.logits.data() + V); k.tra(rt); nen::bat = true; rt.forward_token(m[i], i, true); nen::bat = false;
                const Do e = so(goc.data(), goc.data(), V, m[i + 1]), x = so(goc.data(), rt.logits.data(), V, m[i + 1]), y = so(goc.data(), b.data(), V, m[i + 1]), z = so(goc.data(), d.data(), V, m[i + 1]);
                std::printf("%s\t%d\t%.5f\t%.5f\t%.5f\t%d\t%.5f\t%.5f\t%d\t%.5f\t%.5f\t%d\n", t.c_str(), i, e.ce, x.ce, x.kl, x.top1, y.ce, y.kl, y.top1, z.ce, z.kl, z.top1); } std::fflush(stdout); } return 0; }
    std::vector<std::vector<float>> goc; std::vector<double> ce0; // logit gốc
    for (auto &m : vb) { nen::bat = false; rt.reset_state(); for (int i = 0; i + 1 < int(m.size()); ++i) { rt.forward_token(m[i], i, true); goc.emplace_back(rt.logits.data(), rt.logits.data() + V); ce0.push_back(so(goc.back().data(), goc.back().data(), V, m[i + 1]).ce); } }
    double s0 = 0; for (double e : ce0) s0 += e; std::printf("gốc | %zu vị trí | CE %.4f\n", ce0.size(), s0 / ce0.size()); std::fflush(stdout);
    for (auto &[t, h] : cs) { nen::ch = h; std::size_t j = 0; double kl = 0, d = 0, dd = 0; long dung = 0; nen::bat = true;
        for (auto &m : vb) { rt.reset_state(); for (int i = 0; i + 1 < int(m.size()); ++i, ++j) { rt.forward_token(m[i], i, true); const Do r = so(goc[j].data(), rt.logits.data(), V, m[i + 1]); kl += r.kl; dung += r.top1; const double e = r.ce - ce0[j]; d += e; dd += e * e; } }
        nen::bat = false; const double n = double(j); d /= n; std::printf("%s | top-1 %.2f%% | KL %.4f | CE %+.4f ± %.4f\n", t.c_str(), 100 * dung / n, kl / n, d, std::sqrt((dd / n - d * d) / n)); std::fflush(stdout); nen::kho.clear(); }
}
