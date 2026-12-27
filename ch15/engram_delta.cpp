// Đo tác dụng riêng của tệp .engram_delta: nạp kho đoạn văn vào các xô, hỏi mà không chèn đoạn nào vào ngữ cảnh. Cần chế độ cache vì engine chỉ thu vectơ ở đường khối.
// Dùng: engram_delta MÔ_HÌNH ENGRAM CACHE so_tay.txt so_tay.tsv TỆP_TẠM
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
using namespace n100;
static Qwen4MoeRuntime rt;
int main(int c, char **a) {
    GgufModelFile g; g.open_and_parse(a[1]); rt.load_cache(g, a[2], a[3], 256, omp_get_max_threads(), 2048); rt.use_1bit_lm_head = false; const int V = rt.vocab_size;
    std::vector<std::string> D; { std::ifstream f(a[4]); std::string d; while (std::getline(f, d)) D.push_back(d); }
    std::vector<int32_t> tat; for (auto &d : D) { const auto t = g.encode(d + "\n\n"); tat.insert(tat.end(), t.begin(), t.end()); }
    UserEngramBuilder b(4096); rt.ingest_tokens_to_user_engram(tat, b); std::size_t byte = 0; std::string loi; if (!b.save_atomic(a[6], 48, &byte, &loi)) { std::puts(loi.c_str()); return 1; }
    std::printf("# %zu token, %u xô có dữ liệu trong %u, tệp %zu byte, độ bất ngờ trung bình %.3f\n", tat.size(), b.n_entries(), b.n_buckets(), byte, b.avg_surprise());
    int chu[4]; for (int k = 0; k < 4; ++k) chu[k] = g.encode(std::string(1, char('A' + k)))[0];
    auto logp = [&](const std::vector<float> &l) { std::vector<double> r(V); const float m = *std::max_element(l.begin(), l.end()); double z = 0; for (float x : l) z += std::exp(double(x - m)); z = std::log(z); for (int v = 0; v < V; ++v) r[v] = l[v] - m - z; return r; };
    std::ifstream f(a[5]); std::string d; int n = 0, d0 = 0, d1 = 0, dt = 0; double l0 = 0, l1 = 0, lt = 0, kl = 0; long thu = 0, trung = 0;
    while (std::getline(f, d)) { std::vector<std::string> x; { std::stringstream s(d); std::string t; while (std::getline(s, t, '\t')) x.push_back(t); } const int dung = std::stoi(x[6]) - 1;
        const std::string h = x[1] + "\n\nA. " + x[2] + "\nB. " + x[3] + "\nC. " + x[4] + "\nD. " + x[5] + "\n\nChỉ trả lời bằng một chữ cái: A, B, C hoặc D.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto hoi = [&](const std::string &p, bool ue) { if (ue) rt.enable_user_engram(a[6], 0.30f); const auto m = g.encode(p); rt.reset_state(); for (std::size_t i = 0; i < m.size(); ++i) { const auto s = rt.forward_token(m[i], int(i), i + 1 == m.size()); if (ue) { trung += s.user_engram_hits; ++thu; } } if (ue) rt.disable_user_engram(); return logp(std::vector<float>(rt.logits.data(), rt.logits.data() + V)); };
        auto chon = [&](const std::vector<double> &p) { int m = 0; for (int k = 1; k < 4; ++k) if (p[chu[k]] > p[chu[m]]) m = k; return m; };
        const auto p0 = hoi("<|im_start|>user\n" + h, false), p1 = hoi("<|im_start|>user\n" + h, true), pt = hoi("<|im_start|>user\n[USER-ENGRAM MEMORY]\n" + D[std::stoi(x[0])] + "\n[/USER-ENGRAM MEMORY]\n" + h, false);
        ++n; d0 += chon(p0) == dung; d1 += chon(p1) == dung; dt += chon(pt) == dung; l0 += p0[chu[dung]]; l1 += p1[chu[dung]]; lt += pt[chu[dung]]; for (int v = 0; v < V; ++v) kl += std::exp(p0[v]) * (p0[v] - p1[v]); }
    std::printf("không tài liệu | đúng %d/%d | log xác suất đáp án %.3f\nchỉ .engram_delta | đúng %d/%d | log xác suất đáp án %.3f | trúng %ld/%ld token | KL so với không tài liệu %.4f\nchèn văn bản | đúng %d/%d | log xác suất đáp án %.3f\n", d0, n, l0 / n, d1, n, l1 / n, trung, thu, kl / n, dt, n, lt / n);
}
