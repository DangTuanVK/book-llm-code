// Tính lại bộ chỉ mục QSA theo công thức của transformers bằng số thực 64 bit trên trọng số gốc, so tập token được chọn với engine.
//   doi_chieu THƯ_MỤC_TRỌNG_SỐ_GỐC MẪU     (MẪU.x: đầu vào của tầng 3 và 23 tại mọi token; MẪU.o: vị trí và danh sách engine đã chọn)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
constexpr int D = 2048, HI = 4, DI = 128, R = 32, G = 4, NK = 512; using V = std::vector<double>;
static V doc(const std::string &t) { V v; std::FILE *f = std::fopen(t.c_str(), "rb"); if (!f) { std::printf("thiếu %s\n", t.c_str()); std::exit(1); } uint16_t b; while (std::fread(&b, 2, 1, f) == 1) { const uint32_t u = uint32_t(b) << 16; float x; std::memcpy(&x, &u, 4); v.push_back(x); } std::fclose(f); return v; }
static void chuan(double *x, const V &w) { double s = 0; for (int i = 0; i < DI; ++i) s += x[i] * x[i]; s = 1 / std::sqrt(s / DI + 1e-6); for (int i = 0; i < DI; ++i) x[i] *= s * (1 + w[i]); }   // Qwen4MoeTextRMSNorm nhân với 1 + w
static void quay(double *x, int p) { for (int i = 0; i < R; ++i) { const double a = p * std::pow(1e7, -2.0 * i / (2 * R)), c = std::cos(a), s = std::sin(a), u = x[i], v = x[i + R]; x[i] = u * c - v * s; x[i + R] = u * s + v * c; } }
int main(int, char **argv) {
    std::vector<float> X; { std::FILE *f = std::fopen((std::string(argv[2]) + ".x").c_str(), "rb"); std::fseek(f, 0, SEEK_END); X.resize(std::ftell(f) / 4); std::rewind(f); if (std::fread(X.data(), 4, X.size(), f) != X.size()) return 1; std::fclose(f); }
    const int N = int(X.size() / (2 * D)); const std::string goc = argv[1];
    for (int t = 0; t < 2; ++t) {
        const std::string p = goc + (t ? "/23." : "/3."); const V W = doc(p + "index_qk_proj.bf16"), qn = doc(p + "q_layernorm.bf16"), kn = doc(p + "k_layernorm.bf16"); V Y(std::size_t(N) * (HI + 1) * DI);
        #pragma omp parallel for
        for (int i = 0; i < N; ++i) for (int r = 0; r < (HI + 1) * DI; ++r) { double s = 0; for (int c = 0; c < D; ++c) s += W[std::size_t(r) * D + c] * X[(std::size_t(i) * 2 + t) * D + c]; Y[std::size_t(i) * (HI + 1) * DI + r] = s; }
        V K(std::size_t(N / G) * DI); for (int u = 0; u < N / G; ++u) { double *k = &K[std::size_t(u) * DI]; for (int j = 0; j < G; ++j) for (int d = 0; d < DI; ++d) k[d] += Y[std::size_t(u * G + j) * (HI + 1) * DI + HI * DI + d] / G; chuan(k, kn); quay(k, u * G); }
        std::FILE *f = std::fopen((std::string(argv[2]) + ".o").c_str(), "rb"); int h[2], dem = 0, lan = 0; long khac = 0, tong = 0, trung_het = 0; double hut = 0;
        while (std::fread(h, 4, 2, f) == 2) { std::vector<int> c(h[1]); if (std::fread(c.data(), 4, c.size(), f) != c.size()) return 1; if (dem++ % 2 != t) continue;
            const int n = h[0] + 1, m = n / G; V q(&Y[std::size_t(h[0]) * (HI + 1) * DI], &Y[std::size_t(h[0]) * (HI + 1) * DI] + HI * DI); for (int a = 0; a < HI; ++a) { chuan(&q[a * DI], qn); quay(&q[a * DI], h[0]); }
            std::vector<std::pair<double, int>> s(m); for (int u = 0; u < m; ++u) { double z = 0; for (int a = 0; a < HI; ++a) { double e = 0; for (int d = 0; d < DI; ++d) e += q[a * DI + d] * K[std::size_t(u) * DI + d]; z += std::max(e, 0.0); } s[u] = {z / std::sqrt(double(DI)), u}; }
            std::vector<double> diem(m); for (auto &x : s) diem[x.second] = x.first; std::partial_sort(s.begin(), s.begin() + NK, s.end(), std::greater<>()); std::vector<char> co(m, 0); for (int i = 0; i < NK; ++i) co[s[i].second] = 1;
            int sai = 0; double lech = 0; for (int x : c) if (x < m * G && x % G == 0 && !co[x / G]) { ++sai; lech = std::max(lech, s[NK - 1].first - diem[x / G]); }
            const bool duoi = int(c.size()) == NK * G + n % G; if (!duoi) std::printf("sai số phần tử tại %d\n", h[0]); khac += sai; tong += NK; trung_het += !sai; hut = std::max(hut, lech / (s[0].first - s[m > NK ? NK - 1 : 0].first)); ++lan; }
        std::fclose(f); std::printf("tầng %d: %d vị trí; khối engine chọn khác bản 64 bit: %ld / %ld (%.2f%%); số vị trí trùng hết %ld; khối sai kém ngưỡng nhiều nhất %.4f khoảng điểm (cao nhất - ngưỡng)\n", t ? 23 : 3, lan, khac, tong, 100.0 * khac / tong, trung_het, hut);
    }
}
