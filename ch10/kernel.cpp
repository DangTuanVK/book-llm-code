// Tốc độ một luồng và nhiều luồng của các kernel, theo định dạng và nơi chứa ma trận.
// Dùng: kernel SỐ_LUỒNG MB   (MB = 0: ma trận 64 x 2.048 trong cache L2, một luồng)
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "kernel_moi.hpp"
#include <algorithm>
#include <functional>
#include <random>
#include <string>
using namespace n100;
extern "C" {
#define KH(T, X) void ggml_vec_dot_##T##_##X(int, float *, size_t, const void *, size_t, const void *, size_t, int);
KH(q8_0, q8_0) KH(q4_0, q8_0) KH(q4_K, q8_K) KH(q5_K, q8_K) KH(q6_K, q8_K) KH(iq4_xs, q8_K)
void quantize_row_q8_K_ref(const float *, void *, int64_t); void ggml_gemv_q4_K_8x8_q8_K(int, float *, size_t, const void *, const void *, int, int);
}
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void);
int main(int, char **a) {
    const int T = std::atoi(a[1]); const double MB = std::atof(a[2]); constexpr int K = 2048; std::mt19937 r(1); std::normal_distribution<float> g; ggml_cpu_init();
    std::vector<float> x(K), w(1024 * K); for (float &t : x) t = g(r); for (float &t : w) t = g(r);
    alignas(64) static BlockQ8_0 xq[64]; quantize_row_q8_0_fast(x.data(), xq, K); alignas(64) static uint8_t x0[34 * 64]; alignas(64) static uint8_t xk[8 * 512];
    ggml_quantize_chunk(GGML_TYPE_Q8_0, x.data(), x0, 0, 1, K, nullptr); quantize_row_q8_K_ref(x.data(), xk, K); static BlockQ8K xK[8]; const moi::X32 X(x.data(), K); quantize_row_q8_k(x.data(), xK, K);
    using F = std::function<float(const uint8_t *)>; struct Ca { std::string ten; int kieu; F f; };
#define LC(T, X, v) [&](const uint8_t *p) { float s; ggml_vec_dot_##T##_##X(K, &s, 0, p, 0, v, 0, 1); return s; }
    const std::vector<Ca> CA{
        {"Q8_0 engine", 8, [&](const uint8_t *p) { return vec_dot_q8_0_q8_0_vnni(p, xq, K); }}, {"Q8_0 so_thuc", 8, [&](const uint8_t *p) { return vec_dot_q8_0_avx2(p, x.data(), K); }}, {"Q8_0 llama.cpp", 8, LC(q8_0, q8_0, x0)}, {"Q8_0 dich_128", 8, [&](const uint8_t *p) { return moi::dot_q8_0_dich(p, xq, K); }},
        {"Q8_0 tra_bang", 8, [&](const uint8_t *p) { return moi::dot_q8_0_bang(p, xq, K); }},
        {"Q6_K engine", 14, [&](const uint8_t *p) { return vec_dot_q6_k_q8_k_vnni(p, xK, K); }}, {"Q6_K so_thuc", 14, [&](const uint8_t *p) { return vec_dot_q6_k_avx2(p, x.data(), K); }}, {"Q6_K llama.cpp", 14, LC(q6_K, q8_K, xk)}, {"Q6_K khoi_32", 14, [&](const uint8_t *p) { return moi::dot_q6_k_q8_0(p, xq, K); }},
        {"Q5_K engine", 13, [&](const uint8_t *p) { return vec_dot_q5_k_q8_0_vnni(p, xq, K); }}, {"Q5_K so_thuc", 13, [&](const uint8_t *p) { return vec_dot_q5_k_avx2(p, x.data(), K); }}, {"Q5_K llama.cpp", 13, LC(q5_K, q8_K, xk)}, {"Q5_K viet_lai", 13, [&](const uint8_t *p) { return moi::dot_q45_k<13>(p, X, K); }},
        {"Q4_K engine", 12, [&](const uint8_t *p) { return vec_dot_q4_k_q8_0_vnni(p, xq, K); }}, {"Q4_K so_thuc", 12, [&](const uint8_t *p) { return vec_dot_q4_k_avx2(p, x.data(), K); }}, {"Q4_K llama.cpp", 12, LC(q4_K, q8_K, xk)}, {"Q4_K viet_lai", 12, [&](const uint8_t *p) { return moi::dot_q45_k<12>(p, X, K); }},
        {"IQ4_XS engine", 23, [&](const uint8_t *p) { return vec_dot_iq4_xs_q8_0_vnni(p, xq, K); }}, {"IQ4_XS llama.cpp", 23, LC(iq4_xs, q8_K, xk)},
        {"Q4_0 engine", 2, [&](const uint8_t *p) { return vec_dot_q4_0_q8_0_vnni(p, xq, K); }}, {"Q4_0 llama.cpp", 2, LC(q4_0, q8_0, x0)},
        {"BF16 giai_nen", 30, [&](const uint8_t *p) { static thread_local std::vector<float> t; t.assign(K, 0.f); dequant_row_bf16(p, t.data(), K); __m256 s = _mm256_setzero_ps(); for (int k = 0; k < K; k += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(t.data() + k), _mm256_loadu_ps(x.data() + k), s); return hsum256_ps_qk(s); }}, {"BF16 avx512", 30, [&](const uint8_t *p) { return moi::dot_bf16(p, x.data(), K); }}};
    std::vector<std::pair<int, std::vector<uint8_t>>> Q; auto nen = [&](int kieu) -> const std::vector<uint8_t> & { for (auto &q : Q) if (q.first == kieu) return q.second; std::vector<uint8_t> z(1024 * ggml_row_bytes(kieu, K)); if (kieu == 30) for (size_t i = 0; i < w.size(); ++i) { uint32_t u; std::memcpy(&u, &w[i], 4); const uint16_t h = uint16_t(u >> 16); std::memcpy(&z[2 * i], &h, 2); } else ggml_quantize_chunk((ggml_type)kieu, w.data(), z.data(), 0, 1024, K, nullptr); Q.emplace_back(kieu, std::move(z)); return Q.back().second; };
    auto in = [&](const std::string &t, double s, double trong_so, double byte) { std::printf("%-18s| %7.2f tỉ trọng số/s | %7.2f GB/s\n", t.c_str(), trong_so / s / 1e9, byte / s / 1e9); };
    const int LAP = MB > 0 ? 7 : 400;
    for (auto &c : CA) {
        const size_t rb = ggml_row_bytes(c.kieu, K); const auto &z = nen(c.kieu); const long M = MB > 0 ? long(MB * 1e6 / rb) / (1024 * T) * (1024 * T) : 64; auto *W = (uint8_t *)aligned_alloc(4096, (M * rb + 4095) / 4096 * 4096); double nh = 1e9;
        #pragma omp parallel for schedule(static) num_threads(T)
        for (long m = 0; m < M; ++m) std::memcpy(W + m * rb, z.data() + m % 1024 * rb, rb);
        for (int l = 0; l < LAP; ++l) { const double t0 = omp_get_wtime(); float s = 0;
            if (T == 1) for (long m = 0; m < M; ++m) s += c.f(W + m * rb);
            else {
                #pragma omp parallel for schedule(static) num_threads(T) reduction(+ : s)
                for (long m = 0; m < M; ++m) s += c.f(W + m * rb);
            }
            asm volatile("" ::"x"(s) : "memory"); nh = std::min(nh, omp_get_wtime() - t0); }
        in(c.ten, nh, double(M) * K, double(M) * rb); free(W);
    }
    {   // Q4_K xếp lại 8 hàng của llama.cpp
        const size_t rb = ggml_row_bytes(12, K); const long M = MB > 0 ? long(MB * 1e6 / rb) / (1024 * T) * (1024 * T) : 64; auto bt = ggml_backend_cpu_repack_buffer_type();
        ggml_context *c = ggml_init({1 << 20, nullptr, true}); ggml_tensor *t = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, K, M); auto buf = ggml_backend_alloc_ctx_tensors_from_buft(c, bt); std::vector<uint8_t> n(M * rb); for (long m = 0; m < M; ++m) std::memcpy(&n[m * rb], nen(12).data() + m % 1024 * rb, rb);
        #pragma omp parallel for schedule(static) num_threads(T)
        for (long m = 0; m < M; ++m) std::memset((uint8_t *)t->data + m * rb, 0, rb);
        ggml_backend_tensor_set(t, n.data(), 0, n.size()); std::vector<float> y(M), y1(8); double nh = 1e9; const auto *W = (const uint8_t *)t->data;
        for (int l = 0; l < LAP; ++l) { const double t0 = omp_get_wtime();
            #pragma omp parallel for schedule(static) num_threads(T) if (T > 1)
            for (long m = 0; m < M; m += 64) ggml_gemv_q4_K_8x8_q8_K(K, &y[m], 0, W + m * rb, xk, 1, 64);
            nh = std::min(nh, omp_get_wtime() - t0); }
        for (int m = 0; m < 8; ++m) ggml_vec_dot_q4_K_q8_K(K, &y1[m], 0, &n[m * rb], 0, xk, 0, 1); in("Q4_K xep_lai", nh, double(M) * K, double(M) * rb); std::printf("# xếp lại, kiểm hàng 0 và 5: %.5f %.5f và %.5f %.5f\n", y[0], y1[0], y[5], y1[5]); ggml_backend_buffer_free(buf); ggml_free(c);
    }
}
