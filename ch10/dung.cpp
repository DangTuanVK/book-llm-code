// Kiểm tính đúng: kernel so với tổng tính bằng số nguyên và FP64 trên cùng dữ liệu; và các trường hợp biên.
// Dùng: dung
#include "ggml-cpu.h"
#include "ggml.h"
#include "kernel_moi.hpp"
#include <functional>
#include <random>
#include <string>
extern "C" void ggml_vec_dot_q8_0_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
using namespace n100;
int main() {
    constexpr int K = 2048, M = 4096; ggml_cpu_init(); std::mt19937 r(7); std::normal_distribution<float> g; std::uniform_real_distribution<float> U; std::vector<float> w(size_t(M) * K), wf(K), wn(K);
    for (int m = 0; m < M; ++m) { const float c = std::exp(g(r)); for (int k = 0; k < K; ++k) { float v = g(r); if (U(r) < .001f) v *= 20; w[size_t(m) * K + k] = c * v; } }   // có phần tử lớn bất thường
    struct Ca { std::string ten; int kieu; bool k256; std::function<float(const uint8_t *, const BlockQ8_0 *, const BlockQ8K *, const moi::X32 &)> f; };
    const std::vector<Ca> CA{{"Q8_0 engine", 8, false, [](auto p, auto x, auto, auto &) { return vec_dot_q8_0_q8_0_vnni(p, x, K); }}, {"Q6_K engine", 14, true, [](auto p, auto, auto y, auto &) { return vec_dot_q6_k_q8_k_vnni(p, y, K); }}, {"Q5_K engine", 13, false, [](auto p, auto x, auto, auto &) { return vec_dot_q5_k_q8_0_vnni(p, x, K); }}, {"Q4_K engine", 12, false, [](auto p, auto x, auto, auto &) { return vec_dot_q4_k_q8_0_vnni(p, x, K); }},
        {"IQ4_XS engine", 23, false, [](auto p, auto x, auto, auto &) { return vec_dot_iq4_xs_q8_0_vnni(p, x, K); }}, {"Q4_0 engine", 2, false, [](auto p, auto x, auto, auto &) { return vec_dot_q4_0_q8_0_vnni(p, x, K); }}, {"Q8_0 dich_128", 8, false, [](auto p, auto x, auto, auto &) { return moi::dot_q8_0_dich(p, x, K); }}, {"Q8_0 dich_128_512", 8, false, [](auto p, auto x, auto, auto &) { return moi::dot_q8_0_512(p, x, K); }}, {"Q8_0 tra_bang", 8, false, [](auto p, auto x, auto, auto &) { return moi::dot_q8_0_bang(p, x, K); }}, {"Q5_K viet_lai", 13, false, [](auto p, auto, auto, auto &X) { return moi::dot_q45_k<13>(p, X, K); }}, {"Q4_K viet_lai", 12, false, [](auto p, auto, auto, auto &X) { return moi::dot_q45_k<12>(p, X, K); }}, {"Q6_K khoi_32", 14, false, [](auto p, auto x, auto, auto &) { return moi::dot_q6_k_q8_0(p, x, K); }}};
    std::printf("%d hàng x %d cột. Sai lệch lớn nhất |y - y_64| / (||w|| ||x||)\n", M, K);
    for (auto &c : CA) {
        const size_t rb = ggml_row_size((ggml_type)c.kieu, K); std::vector<uint8_t> z(M * rb); ggml_quantize_chunk((ggml_type)c.kieu, w.data(), z.data(), 0, M, K, nullptr); double mx = 0; std::mt19937 q(3); int khac = 0;
        for (int m = 0; m < M; ++m) {
            float x[K]; for (float &t : x) { t = g(q); if (U(q) < .001f) t *= 30; } BlockQ8_0 a[K / 32]; BlockQ8K b[K / 256]; quantize_row_q8_0_fast(x, a, K); quantize_row_q8_k(x, b, K);
            ggml_get_type_traits((ggml_type)c.kieu)->to_float(&z[m * rb], wf.data(), K); double y = 0, nw = 0, nx = 0; for (int k = 0; k < K; ++k) { const double v = c.k256 ? double(b[k / 256].d) * b[k / 256].qs[k % 256] : double(a[k / 32].d) * a[k / 32].qs[k % 32]; y += wf[k] * v; nw += double(wf[k]) * wf[k]; nx += v * v; }
            const double e = std::fabs(c.f(&z[m * rb], a, b, moi::X32(x, K)) - y) / std::sqrt(nw * nx); mx = std::max(mx, e); khac += e > 1e-6; }
        std::printf("%-18s| %.2e | %d hàng lệch quá 1e-6\n", c.ten.c_str(), mx, khac);
    }
    // Biên: mọi mã w ở giá trị cực, x = -127 hoặc 127, bước bằng 1
    std::printf("\nBốn khối 32, w cùng một mã, x cùng một mã, bước 1\n"); alignas(32) uint8_t W[136] = {}; const uint16_t mot = gguf_f32_to_f16(1.f);
    for (int vw : {-128, -127, 127}) for (int vx : {-127, 127}) {
        for (int b = 0; b < 4; ++b) { std::memcpy(W + 34 * b, &mot, 2); std::memset(W + 34 * b + 2, vw, 32); } BlockQ8_0 x[4]; for (auto &t : x) { t.d = 1; t.bias_q4 = -8.f * 32 * vx; std::memset(t.qs, vx, 32); std::memset(t.aqs, 127, 32); }
        struct Khoi { uint16_t d; int8_t q[32]; } y[4]; for (auto &t : y) { t.d = mot; std::memset(t.q, vx, 32); } float lc; ggml_vec_dot_q8_0_q8_0(128, &lc, 0, W, 0, y, 0, 1);
        std::printf("w = %4d, x = %4d: đúng %9d | engine %9.0f | dich_128 %9.0f | llama.cpp (w, x) %9.0f\n", vw, vx, 128 * vw * vx, vec_dot_q8_0_q8_0_vnni(W, x, 128), moi::dot_q8_0_dich(W, x, 128), lc); }
}
