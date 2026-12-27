// Cross-entropy của mô hình khi thay kernel. Dùng: ce MÔ_HÌNH ENGRAM VĂN_BẢN NHÃN CHỌN...   (CHỌN: 0, hoặc tổng của 1 = Q4_K, 2 = Q5_K, 4 = Q6_K, 8 = BF16, 16 = nhiễu đối chứng, 32 = so trực tiếp)
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <fstream>
using namespace n100;
int main(int c, char **a) {
    GgufModelFile g; g.open_and_parse(a[1]); static Qwen4MoeRuntime rt; rt.load_native(g, a[2], 24, 2048); rt.use_1bit_lm_head = false; std::vector<double> goc;
    std::vector<std::vector<int32_t>> vb; { std::ifstream f(a[3]); std::string d; while (std::getline(f, d)) { const auto t = d.find('\t'); if (d.substr(0, t) != a[4]) continue; auto m = g.encode(d.substr(t + 1)); if (m.size() > 256) m.resize(256); vb.push_back(m); } }
    for (int i = 5; i < c; ++i) {
        kernel_chon = std::atoi(a[i]); std::vector<double> ce;
        for (auto &m : vb) { rt.reset_state(); for (std::size_t j = 0; j + 1 < m.size(); ++j) { rt.forward_token(m[j], int(j), true); const float *l = rt.logits.data(), mx = *std::max_element(l, l + rt.vocab_size); double z = 0;
            #pragma omp parallel for reduction(+ : z) num_threads(8)
            for (int v = 0; v < rt.vocab_size; ++v) z += std::exp(double(l[v] - mx));
            ce.push_back(std::log(z) + mx - l[m[j + 1]]); } }
        if (goc.empty()) goc = ce; double s = 0, d = 0, dd = 0; for (std::size_t j = 0; j < ce.size(); ++j) { const double e = ce[j] - goc[j]; s += ce[j]; d += e; dd += e * e; } const double n = double(ce.size()); d /= n;
        std::printf("%s kernel_chon=%2d: %zu token, CE %.4f, thay đổi %+.4f ± %.4f\n", a[4], kernel_chon, ce.size(), s / n, d, std::sqrt(std::max(0.0, dd / n - d * d) / n)); if (kernel_chon & 32) std::printf("lệch lớn nhất trên %ld hàng Q4_K: %.2e, trên %ld hàng Q5_K: %.2e\n", so_hang[0], lech_max[0], so_hang[1], lech_max[1]); std::fflush(stdout);
    }
}
