// Sinh tham lam bằng nhánh --native và ghi, tại mỗi vị trí, bốn token nháp liên tiếp của đầu MTP.
// Dùng: sinh_nhap MÔ_HÌNH ENGRAM YÊU_CẦU.tsv SỐ_TOKEN > nhật ký.   Mỗi dòng yêu cầu: nhãn<TAB>nội dung (\n là xuống dòng).
// Ra: "P nhãn token..." cho prompt; "G nhãn token d1..d4 c1..c4 beta" với beta = tổng min(p, q) của token kế tiếp ở nhiệt độ 1.
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <fstream>
using namespace n100;
static std::vector<float> xac_suat(const float *l, int V) { const float m = *std::max_element(l, l + V); std::vector<float> p(V); double z = 0; for (int i = 0; i < V; ++i) z += p[i] = std::exp(l[i] - m); for (auto &x : p) x /= z; return p; }
int main(int, char **a) {
    const int nt = omp_get_max_threads(), N = std::atoi(a[4]); constexpr int K = 4; GgufModelFile g; g.open_and_parse(a[1]); static Qwen4MoeRuntime rt; rt.load_native(g, a[2], nt, 4096); rt.use_1bit_lm_head = false; if (!rt.enable_mtp(256)) return 1;
    const int V = rt.vocab_size; std::vector<float> nhap(V), h(Qwen4MoeRuntime::HC_DIM); std::ifstream f(a[3]); std::string d; double tn = 0, tm = 0; long dem = 0, luot = 0;
    auto du = [&](const float *hv, int32_t t, int vt) { const float *hs[1] = {hv}; double ms = 0; rt.mtp_catchup_and_draft_n(hs, &t, 1, vt, nhap.data(), &ms); tn += ms; ++luot; return int32_t(std::max_element(nhap.begin(), nhap.end()) - nhap.begin()); };
    while (std::getline(f, d)) { const auto t = d.find('\t'); const std::string ten = d.substr(0, t); std::string s = d.substr(t + 1); for (std::size_t i; (i = s.find("\\n")) != s.npos;) s.replace(i, 2, "\n");
        const auto m = g.encode("<|im_start|>user\n" + s + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"); std::printf("P\t%s", ten.c_str()); for (int x : m) std::printf(" %d", x); std::puts("");
        rt.reset_state(); int vt = 0; for (; vt < int(m.size()); ++vt) { if (vt) { std::copy_n(rt.last_trunk_h.data(), h.size(), h.data()); du(h.data(), m[vt], vt - 1); } rt.forward_token(m[vt], vt, vt + 1 == int(m.size())); }
        int32_t tk = rt.argmax_logits_ptr(rt.logits.data()); const int32_t het = g.encode("<|im_end|>")[0];
        for (int n = 0; n < N && tk != het && tk != g.eos_id; ++n, ++vt) { int32_t dk[K]; float c[K]; std::vector<float> q1; int32_t x = tk; std::copy_n(rt.last_trunk_h.data(), h.size(), h.data());
            for (int k = 0; k < K; ++k) { dk[k] = x = du(h.data(), x, vt - 1 + k); auto q = xac_suat(nhap.data(), V); c[k] = q[x]; if (!k) q1 = std::move(q); std::copy_n(rt.mtp.last_h_out.data(), h.size(), h.data()); }
            tm += rt.forward_token(tk, vt, true).total_ms; ++dem; const auto p = xac_suat(rt.logits.data(), V); double beta = 0; for (int i = 0; i < V; ++i) beta += std::min(p[i], q1[i]);
            std::printf("G\t%s\t%d\t%d %d %d %d\t%.4f %.4f %.4f %.4f\t%.5f\n", ten.c_str(), tk, dk[0], dk[1], dk[2], dk[3], c[0], c[1], c[2], c[3], beta); tk = rt.argmax_logits_ptr(rt.logits.data()); }
        std::printf("E\t%s\t%d\n", ten.c_str(), tk); std::fflush(stdout); }
    std::printf("# mô hình chính %.1f ms mỗi token, một lượt nháp %.2f ms, %d luồng\n", tm / dem, tn / luot, nt);
}
