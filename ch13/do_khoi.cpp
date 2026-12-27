// Chi phí và sai khác của lượt chạy khối B token so với chạy từng token, trong chế độ cache nén.
// Dùng: do_khoi MÔ_HÌNH ENGRAM CACHE NHẬT_KÝ_sinh_nhap NHÃN SỐ_TOKEN.  Lớp đầu ra luôn tính đầy đủ (không nạp phép sàng), nên cột "đầu ra" lớn hơn trong engine. Chuỗi token lấy từ nhật ký; mọi khối được nhận trọn vẹn.
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
using namespace n100;
int main(int, char **a) {
    std::vector<int32_t> m; { std::ifstream f(a[4]); std::string d; while (std::getline(f, d)) { std::stringstream s(d); std::string k, t; s >> k >> t; if (t != a[5]) continue; int32_t x; if (k == "P") while (s >> x) m.push_back(x); else if (k == "G" && s >> x) m.push_back(x); } }
    const int N = std::atoi(a[6]), nt = omp_get_max_threads(); GgufModelFile g; g.open_and_parse(a[1]); static Qwen4MoeRuntime rt; rt.load_cache(g, a[2], a[3], 256, nt, 2048); rt.use_1bit_lm_head = false; const int V = rt.vocab_size;
    if (int(m.size()) < N + 24) { std::fprintf(stderr, "chuỗi ngắn: %zu\n", m.size()); return 1; }
    m.resize(N + 24); std::vector<std::vector<float>> goc; double t1 = 0;
    auto chay = [&](int B, int bg, bool ghi) { rt.moe_spec_budget = bg; rt.reset_state(); int i = 0; for (; i < 24; ++i) rt.forward_token(m[i], i, false);
        double ms = 0, moe = 0, day = 0, hc = 0, ple = 0, lm = 0, kl = 0; long n = 0, trung = 0, luot = 0, cg = 0;
        for (; i + B <= int(m.size()); i += B, ++luot) { const auto st = B == 1 ? rt.forward_token(m[i], i, true) : rt.forward_tokens_batch(m.data() + i, B, i, true, true, B - 1); ms += st.total_ms; moe += st.moe_cpu_ms; day += st.dense_ms; hc += st.hc_ms; ple += st.ple_ms; lm += st.lm_head_ms; cg += st.active_experts;
            for (int b = 0; b < B; ++b, ++n) { const float *q = B == 1 ? rt.logits.data() : rt.batch_logits[b].data(); if (ghi) { goc.emplace_back(q, q + V); continue; } const auto &p = goc[i + b - 24]; trung += rt.argmax_logits_ptr(p.data()) == rt.argmax_logits_ptr(q);
                const float mp = *std::max_element(p.begin(), p.end()), mq = *std::max_element(q, q + V); double zp = 0, zq = 0, k = 0; for (int v = 0; v < V; ++v) zp += std::exp(p[v] - mp), zq += std::exp(q[v] - mq); const double c = std::log(zq) + mq - std::log(zp) - mp;
                for (int v = 0; v < V; ++v) k += std::exp(p[v] - mp) / zp * (p[v] - q[v] + c); kl += k; } }
        if (B == 1 && ghi) t1 = ms / luot;
        std::printf("B %d | ngân sách %2d | %.1f ms mỗi lượt, %.2f lần B = 1 | attention %.1f trộn %.1f engram %.1f MoE %.1f đầu ra %.1f | chuyên gia mỗi tầng %.1f", B, bg, ms / luot, t1 > 0 ? ms / luot / t1 : 1., day / luot, hc / luot, ple / luot, moe / luot, lm / luot, double(cg) / luot / 40);
        if (!ghi) std::printf(" | trùng top-1 %ld/%ld, KL %.5f", trung, n, kl / n); std::puts(""); std::fflush(stdout); };
    std::printf("# %s, %d token, %d luồng\n", a[5], N, nt); chay(1, 0, true); chay(1, 0, false); for (int B : {2, 3, 4, 5, 6, 8}) { chay(B, 0, false); if (B >= 4) chay(B, 16, false); }
}
