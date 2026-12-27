// Đo sai số của các định dạng trên trọng số gốc của Qwen4, và sai số ở đầu ra với vector x thật.
// Dùng: do_sai_so THƯ_MỤC_LÀM_VIỆC TỆP.gguf
#include "ggml.h"
#include "kernel_gguf_qk.hpp"
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <vector>
using V = std::vector<float>;
struct Lat { std::string ten; long a, b; int kieu, K, M; V goc; };
static V doc_goc(const std::string &tep) {
    std::ifstream f(tep, std::ios::binary); std::string s((std::istreambuf_iterator<char>(f)), {});
    V r(s.size() / 2); n100::dequant_row_bf16(reinterpret_cast<const uint8_t *>(s.data()), r.data(), (int)r.size()); return r;
}
static double snr(const V &w, const V &q) { double s = 0, e = 0; for (size_t i = 0; i < w.size(); ++i) { s += (double)w[i] * w[i]; e += ((double)w[i] - q[i]) * ((double)w[i] - q[i]); } return 10 * std::log10(s / e); }
static V giai(const uint8_t *p, int kieu, int M, int K) {
    V r((size_t)M * K); const auto rb = ggml_row_size((ggml_type)kieu, K);
    #pragma omp parallel for
    for (int m = 0; m < M; ++m) ggml_get_type_traits((ggml_type)kieu)->to_float(p + m * rb, r.data() + (size_t)m * K, K);
    return r;
}
static std::vector<uint8_t> nen(const V &w, int kieu, int M, int K) {
    const auto rb = ggml_row_size((ggml_type)kieu, K); std::vector<uint8_t> o(rb * M); ggml_quantize_init((ggml_type)kieu);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int m = 0; m < M; ++m) ggml_get_type_traits((ggml_type)kieu)->from_float_ref ? (void)ggml_quantize_chunk((ggml_type)kieu, w.data() + (size_t)m * K, o.data() + m * rb, 0, 1, K, nullptr) : (void)0;
    return o;
}
static void nhan(const float *W, const float *x, int M, int K, double *y) {
    #pragma omp parallel for
    for (int m = 0; m < M; ++m) { double s = 0; for (int k = 0; k < K; ++k) s += (double)W[(size_t)m * K + k] * x[k]; y[m] = s; } }
int main(int, char **a) {
    const std::string W = a[1]; std::vector<Lat> L; { std::ifstream f(W + "/vung.txt"); Lat l; while (f >> l.ten >> l.a >> l.b >> l.kieu >> l.K >> l.M) L.push_back(l); }
    int fd = open(a[2], O_RDONLY); struct stat st; fstat(fd, &st); auto *tep = (const uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    const std::vector<int> KIEU{GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_0, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K};
    std::printf("SNR (dB) của trọng số, lượng tử hóa lại từ bản gốc, không dùng imatrix\n%-9s%8s", "tensor", "đỉnh/rms"); for (int k : KIEU) std::printf("%8s", ggml_type_name((ggml_type)k)); std::printf("   tệp GGUF (kiểu, SNR)\n");
    std::map<std::string, std::map<int, V>> Q; std::map<int, double> tong; size_t lech = 0, dem = 0;
    for (auto &l : L) {
        const auto cham = l.ten.find('.'); const std::string lop = l.ten.substr(0, cham), k = cham == std::string::npos ? "" : l.ten.substr(cham + 1);
        if (k == "gate" || k == "up") { V g = doc_goc(W + "/goc/" + lop + ".gate_up.bf16"); const size_t n = 512ull * 2048; for (int e = 0; e < 16; ++e) l.goc.insert(l.goc.end(), g.begin() + (2 * e + (k == "up")) * n, g.begin() + (2 * e + 1 + (k == "up")) * n); }
        else l.goc = doc_goc(W + "/goc/" + l.ten + ".bf16");
        if (l.ten == "L0.out") {   // bộ chuyển đổi GGUF xếp lại 32 đầu Value: (nhóm k, v) thành (v, k)
            V g = l.goc; for (int m = 0; m < l.M; ++m) for (int k = 0; k < 16; ++k) for (int v = 0; v < 2; ++v) for (int i = 0; i < 128; ++i) l.goc[(size_t)m * l.K + (v * 16 + k) * 128 + i] = g[(size_t)m * l.K + (k * 2 + v) * 128 + i]; }
        double s = 0, mx = 0; for (float x : l.goc) { s += (double)x * x; mx = std::max(mx, (double)std::fabs(x)); }
        std::printf("%-9s%8.1f", l.ten.c_str(), mx / std::sqrt(s / l.goc.size()));
        for (int kieu : KIEU) { auto z = nen(l.goc, kieu, l.M, l.K); V d = giai(z.data(), kieu, l.M, l.K); double r = snr(l.goc, d); std::printf("%8.2f", r); tong[kieu] += r; if (kieu == l.kieu || kieu == GGML_TYPE_Q4_0 || kieu == GGML_TYPE_Q4_K || kieu == GGML_TYPE_IQ4_XS) Q[l.ten][kieu] = std::move(d); }
        V t = giai(tep + l.a, l.kieu, l.M, l.K); {   // hàm giải nén của dee phải cho đúng từng số như ggml
            V u(t.size()); const auto rb = n100::ggml_row_bytes(l.kieu, l.K); for (int m = 0; m < l.M; ++m) n100::dequant_row_ggml(tep + l.a + m * rb, l.kieu, u.data() + (size_t)m * l.K, l.K);
            for (size_t i = 0; i < t.size(); ++i) lech += t[i] != u[i]; dem += t.size(); } std::printf("   %-7s%7.2f\n", ggml_type_name((ggml_type)l.kieu), snr(l.goc, t)); Q[l.ten][-1] = std::move(t);
    }
    std::printf("%-17s", "trung bình"); for (int k : KIEU) std::printf("%8.2f", tong[k] / L.size()); std::printf("\n%-17s", "bit mỗi trọng số"); for (int k : KIEU) std::printf("%8.4f", 8.0 * ggml_row_size((ggml_type)k, 256) / 256); std::printf("\n");
    std::printf("giải nén bằng dee và ggml: %zu trên %zu số khác nhau\n", lech, dem);
    // Sai số đầu ra: SNR của Wx, với x thật và x ngẫu nhiên cùng độ lớn
    struct T { double s = 0, e[6]{}, g = 0, sr = 0, er[2]{}; int n = 0; double dinh = 0; }; std::map<std::string, T> kq;
    std::ifstream f(W + "/x.bin", std::ios::binary); long h[3]; std::mt19937 rng(1); std::normal_distribution<float> N;
    while (f.read((char *)h, 24)) {
        V x(h[2]); f.read((char *)x.data(), 4 * h[2]);
        for (auto &l : L) if (h[0] >= l.a && h[0] < l.b && h[2] == l.K) {
            T &t = kq[l.ten]; if (t.n >= 120) break;
            const auto rb = ggml_row_size((ggml_type)l.kieu, l.K); const int m0 = (int)((h[0] - l.a) / rb), M = std::min((int)h[1], l.M - m0); const size_t o = (size_t)m0 * l.K;
            std::vector<double> y(M), z(M); V d(M); auto cong = [&](auto &u, double &e) { for (int m = 0; m < M; ++m) e += (u[m] - y[m]) * (u[m] - y[m]); };
            nhan(l.goc.data() + o, x.data(), M, l.K, y.data()); { double a = 0, b = 0, c = 0; for (double v : y) a += v * v; for (float v : x) b += (double)v * v; for (size_t i = o; i < o + (size_t)M * l.K; ++i) c += (double)l.goc[i] * l.goc[i]; t.s += a; t.g += b * c / l.K; }
            nhan(Q[l.ten][-1].data() + o, x.data(), M, l.K, z.data()); cong(z, t.e[0]);                       // tệp GGUF, x chính xác
            n100::gemv_ggml_avx2(tep + h[0], l.kieu, x.data(), d.data(), M, l.K, 1); cong(d, t.e[1]);        // tệp GGUF, x lượng tử: đúng phép tính của engine
            nhan(Q[l.ten][l.kieu].data() + o, x.data(), M, l.K, z.data()); cong(z, t.e[2]);                    // cùng kiểu, không imatrix
            std::vector<n100::BlockQ8_0> xb(l.K / 32); n100::quantize_row_q8_0_fast(x.data(), xb.data(), l.K); V xq(l.K); for (int k = 0; k < l.K; ++k) xq[k] = xb[k / 32].d * xb[k / 32].qs[k % 32];
            nhan(l.goc.data() + o, xq.data(), M, l.K, z.data()); cong(z, t.e[3]);                              // trọng số gốc, x lượng tử
            for (int b = 0; b < l.K; b += 256) { float m = 0; for (int k = b; k < b + 256; ++k) m = std::max(m, std::fabs(x[k])); for (int k = b; k < b + 256; ++k) xq[k] = m / 127 * std::round(x[k] / (m / 127)); }
            nhan(l.goc.data() + o, xq.data(), M, l.K, z.data()); cong(z, t.e[5]);                              // như trên, khối 256
            nhan(Q[l.ten][GGML_TYPE_Q4_0].data() + o, x.data(), M, l.K, z.data()); cong(z, t.e[4]);
            double s = 0, mx = 0; for (float v : x) { s += (double)v * v; mx = std::max(mx, (double)std::fabs(v)); } t.dinh += mx / std::sqrt(s / l.K);
            V r(l.K); for (auto &v : r) v = N(rng); nhan(l.goc.data() + o, r.data(), M, l.K, y.data()); for (double v : y) t.sr += v * v;
            nhan(Q[l.ten][-1].data() + o, r.data(), M, l.K, z.data()); cong(z, t.er[0]); nhan(Q[l.ten][l.kieu].data() + o, r.data(), M, l.K, z.data()); cong(z, t.er[1]); ++t.n; break;
        }
    }
    std::printf("\nSNR (dB) của y = Wx, x ghi từ mô hình khi chạy\n%-9s%6s%9s%10s%10s%12s%10s%8s%12s%12s%8s%8s\n", "tensor", "số x", "đỉnh/rms", "tệp GGUF", "engine", "ko imatrix", "chỉ x nén", "q4_0", "tệp,x ngẫu", "ko im,ngẫu", "x k256", "G (dB)");
    for (auto &l : L) { T &t = kq[l.ten]; if (!t.n) { std::printf("%-9s%6d\n", l.ten.c_str(), 0); continue; } auto g = [](double s, double e) { return 10 * std::log10(s / e); };
        std::printf("%-9s%6d%9.1f%10.2f%10.2f%12.2f%10.2f%8.2f%12.2f%12.2f%8.2f%8.2f\n", l.ten.c_str(), t.n, t.dinh / t.n, g(t.s, t.e[0]), g(t.s, t.e[1]), g(t.s, t.e[2]), g(t.s, t.e[3]), g(t.s, t.e[4]), g(t.sr, t.er[0]), g(t.sr, t.er[1]), g(t.s, t.e[5]), g(t.s, t.g)); }
}
