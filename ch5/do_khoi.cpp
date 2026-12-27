// SNR của lượng tử hóa đối xứng theo độ dài khối B, trên trọng số gốc. Dùng: do_khoi THƯ_MỤC_GỐC
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
int main(int, char **a) {
    struct { const char *ten; int K; } T[] = {{"L16.down", 512}, {"L3.q", 2048}, {"L0.out", 4096}, {"lm_head", 2048}};
    for (int bit : {8, 4}) { const int n = (1 << (bit - 1)) - 1; std::printf("%d bit: SNR (dB)\n%-10s", bit, "tensor"); for (int B : {32, 64, 128, 256, 512}) std::printf("%9d", B); std::printf("%9s%9s\n", "cả hàng", "cả ma trận");
        for (auto &t : T) {
            std::ifstream f(std::string(a[1]) + "/" + t.ten + ".bf16", std::ios::binary); std::string s((std::istreambuf_iterator<char>(f)), {}); std::vector<float> w(s.size() / 2);
            for (size_t i = 0; i < w.size(); ++i) { uint16_t h; std::memcpy(&h, &s[2 * i], 2); uint32_t u = (uint32_t)h << 16; std::memcpy(&w[i], &u, 4); }
            std::printf("%-10s", t.ten);
            for (size_t B : {(size_t)32, (size_t)64, (size_t)128, (size_t)256, (size_t)512, (size_t)t.K, w.size()}) { double S = 0, E = 0;
                #pragma omp parallel for reduction(+:S,E)
                for (size_t b = 0; b < w.size(); b += B) { float m = 0; for (size_t i = b; i < b + B; ++i) m = std::max(m, std::fabs(w[i])); const float d = m / n; for (size_t i = b; i < b + B; ++i) { double e = w[i] - (d ? d * std::round(w[i] / d) : 0); S += (double)w[i] * w[i]; E += e * e; } }
                std::printf("%9.2f", 10 * std::log10(S / E)); }
            std::printf("\n"); } }
}
