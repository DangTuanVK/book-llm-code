// So các cách đưa một đoạn tài liệu vào ngữ cảnh: tính lại toàn bộ, chỉ ghép KV (cách của engine), ghép KV kèm trạng thái Gated DeltaNet, chỉ dùng trạng thái.
// Dùng: ghep_kv MÔ_HÌNH ENGRAM đoạn.txt hỏi.tsv BẮT_ĐẦU SỐ_CÂU BƯỚC      hỏi.tsv: chỉ số đoạn, câu hỏi, bốn lựa chọn, đáp án 1–4
#include "qwen4_moe_runtime.hpp"
#include "user_engram_qsa_kv.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
using namespace n100;
static Qwen4MoeRuntime rt;
struct Chup { std::vector<uint16_t> s; std::vector<float> c, p;
    void luu() { s.assign(rt.dn_state.data(), rt.dn_state.data() + rt.dn_state.size()); c.assign(rt.dn_conv_state.data(), rt.dn_conv_state.data() + rt.dn_conv_state.size()); p = rt.ple_conv_state; }
    void tra() { std::copy(s.begin(), s.end(), rt.dn_state.data()); std::copy(c.begin(), c.end(), rt.dn_conv_state.data()); rt.ple_conv_state = p; } };
static void chay(const std::vector<int32_t> &m, int &vt, bool cuoi) { for (std::size_t i = 0; i < m.size(); ++i, ++vt) rt.forward_token(m[i], vt, cuoi && i + 1 == m.size()); }
static void lich_su(const std::vector<int32_t> &m, int vt) { rt.token_history.resize(vt + m.size()); std::copy(m.begin(), m.end(), rt.token_history.begin() + vt); }
int main(int c, char **a) {
    GgufModelFile g; g.open_and_parse(a[1]); rt.load_native(g, a[2], omp_get_max_threads(), 2048); rt.use_1bit_lm_head = false; const int V = rt.vocab_size;
    std::vector<std::string> D; { std::ifstream f(a[3]); std::string d; while (std::getline(f, d)) D.push_back(d); } std::ifstream f(a[4]); std::string d; const int dau = std::atoi(a[5]), so = std::atoi(a[6]), buoc = std::atoi(a[7]);
    int chu[4]; for (int k = 0; k < 4; ++k) chu[k] = g.encode(std::string(1, char('A' + k)))[0];
    std::vector<float> goc; auto logp = [&](const float *l) { std::vector<double> r(V); const float m = *std::max_element(l, l + V); double z = 0; for (int v = 0; v < V; ++v) z += std::exp(double(l[v] - m)); z = std::log(z); for (int v = 0; v < V; ++v) r[v] = l[v] - m - z; return r; };
    for (int i = 0, n = 0; std::getline(f, d) && n < so; ++i) { if (i < dau || (i - dau) % buoc) continue; ++n; std::vector<std::string> x; { std::stringstream s(d); std::string t; while (std::getline(s, t, '\t')) x.push_back(t); } const int dung = std::stoi(x[6]) - 1;
        const auto P = g.encode("<|im_start|>user\n[USER-ENGRAM MEMORY]\n"), T = g.encode("\n---\n[DOCUMENT: so_tay]\n" + D[std::stoi(x[0])] + "\n"), P0 = g.encode("<|im_start|>user\n"); const std::string h = x[1] + "\n\nA. " + x[2] + "\nB. " + x[3] + "\nC. " + x[4] + "\nD. " + x[5] + "\n\nChỉ trả lời bằng một chữ cái: A, B, C hoặc D.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const auto H = g.encode("\n[/USER-ENGRAM MEMORY]\n" + h), H0 = g.encode(h);
        auto ghi = [&](const char *t) { const float *l = rt.logits.data(); const auto q = logp(l); int m = 0; for (int k = 1; k < 4; ++k) if (l[chu[k]] > l[chu[m]]) m = k; double kl = 0; if (!goc.empty()) { const auto p = logp(goc.data()); for (int v = 0; v < V; ++v) kl += std::exp(p[v]) * (p[v] - q[v]); }
            std::printf("%d\t%s\t%d\t%d\t%.4f\t%.4f\t%zu\n", i, t, m == dung, m, q[chu[dung]], kl, T.size()); std::fflush(stdout); };
        int vt = 0; rt.reset_state(); chay(P, vt, false); const int s0 = vt; Chup s1, s2; s1.luu(); chay(T, vt, false); s2.luu(); const auto kv = qsa_kv_extract_pre_rope(rt, s0, int(T.size()), 0); chay(H, vt, true); goc.assign(rt.logits.data(), rt.logits.data() + V); ghi("tinh_lai");
        auto lai = [&](bool k, bool s, const char *t) { rt.reset_state(); int v = s0; lich_su(P, 0); (s ? s2 : s1).tra(); if (k) { qsa_kv_splice_with_rope(rt, kv, v); lich_su(T, v); v += int(T.size()); } chay(H, v, true); ghi(t); };
        lai(true, false, "ghep_kv"); lai(true, true, "ghep_kv_trang_thai"); lai(false, true, "chi_trang_thai"); // hai đoạn: đoạn gây nhiễu đứng trước, đoạn cần tìm đứng sau; mỗi đoạn được tính riêng ngay sau P
        const auto N = g.encode("\n---\n[DOCUMENT: so_tay]\n" + D[(std::stoi(x[0]) + 1) % D.size()] + "\n"); rt.reset_state(); vt = 0; chay(P, vt, false); chay(N, vt, false); const auto kn = qsa_kv_extract_pre_rope(rt, s0, int(N.size()), 0);
        rt.reset_state(); vt = 0; chay(P, vt, false); chay(N, vt, false); chay(T, vt, false); chay(H, vt, true); goc.assign(rt.logits.data(), rt.logits.data() + V); ghi("hai_doan_tinh_lai");
        rt.reset_state(); lich_su(P, 0); s1.tra(); vt = s0; qsa_kv_splice_with_rope(rt, kn, vt); lich_su(N, vt); vt += int(N.size()); qsa_kv_splice_with_rope(rt, kv, vt); lich_su(T, vt); vt += int(T.size()); chay(H, vt, true); ghi("hai_doan_ghep_kv");
        goc.clear(); rt.reset_state(); vt = 0; chay(P0, vt, false); chay(H0, vt, true); ghi("khong_tai_lieu"); }
}
