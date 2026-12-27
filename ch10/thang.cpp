// Thang tối ưu của tích vô hướng Q8_0, ma trận 8 x 2.048 nằm trong cache L1. Dùng: taskset -c 4 thang
#include "dem.hpp"
#include "kernel_moi.hpp"
#include <chrono>
#include <random>
using namespace n100;
constexpr int M = 8, K = 2048;
#define KHONG __attribute__((noipa, optimize("no-tree-vectorize,no-tree-slp-vectorize")))
#define TU __attribute__((noipa))
static float so(const uint8_t *p) { uint16_t u; std::memcpy(&u, p, 2); return _cvtsh_ss(u); }
KHONG static float thuc(const uint8_t *w, const float *x) { float y = 0; for (int b = 0; b < K / 32; ++b) { const uint8_t *p = w + 34 * b; const float d = so(p); for (int i = 0; i < 32; ++i) y += d * float((int8_t)p[2 + i]) * x[32 * b + i]; } return y; }
KHONG static float nguyen(const uint8_t *w, const BlockQ8_0 *x) { float y = 0; for (int b = 0; b < K / 32; ++b) { const uint8_t *p = w + 34 * b; int s = 0; for (int i = 0; i < 32; ++i) s += int((int8_t)p[2 + i]) * x[b].qs[i]; y += so(p) * x[b].d * s; } return y; }
TU static float nguyen_gcc(const uint8_t *w, const BlockQ8_0 *x) { float y = 0; for (int b = 0; b < K / 32; ++b) { const uint8_t *p = w + 34 * b; int s = 0; for (int i = 0; i < 32; ++i) s += int((int8_t)p[2 + i]) * x[b].qs[i]; y += so(p) * x[b].d * s; } return y; }
template <int A, bool VNNI> TU static float n256(const uint8_t *w, const BlockQ8_0 *x) {   // A tổng riêng; chuyển dấu như engine
    __m256 a[A] = {}; const __m256i z = _mm256_setzero_si256(), m = _mm256_set1_epi8(-127), mot = _mm256_set1_epi16(1);
    for (int b = 0; b < K / 32; b += A)
        #pragma GCC unroll 4
        for (int j = 0; j < A; ++j) { const uint8_t *p = w + 34 * (b + j); const __m256i q = _mm256_max_epi8(_mm256_loadu_si256((const __m256i *)(p + 2)), m), ax = _mm256_loadu_si256((const __m256i *)x[b + j].aqs), s = _mm256_sign_epi8(q, _mm256_loadu_si256((const __m256i *)x[b + j].qs));
            const __m256i P = VNNI ? _mm256_dpbusd_epi32(z, ax, s) : _mm256_madd_epi16(_mm256_maddubs_epi16(ax, s), mot); a[j] = _mm256_fmadd_ps(_mm256_set1_ps(so(p) * x[b + j].d), _mm256_cvtepi32_ps(P), a[j]); }
    for (int j = 1; j < A; ++j) a[0] = _mm256_add_ps(a[0], a[j]);
    return hsum256_ps_qk(a[0]);
}
// Cùng phép tính, dữ liệu xếp lại: mã của w và của x căn lề 32 byte, hệ số nằm riêng. BANG: hệ số đã đổi sẵn sang FP32.
template <bool BANG> TU static float can_le(const int8_t *q, const uint16_t *d16, const float *d32, const int8_t *xs, const uint8_t *xa, const float *xd) {
    __m256 a[4] = {}; const __m256i z = _mm256_setzero_si256(), m = _mm256_set1_epi8(-127);
    for (int b = 0; b < K / 32; b += 4)
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) { const int c = b + j; const __m256i s = _mm256_sign_epi8(_mm256_max_epi8(_mm256_load_si256((const __m256i *)(q + 32 * c)), m), _mm256_load_si256((const __m256i *)(xs + 32 * c)));
            const __m256 h = BANG ? _mm256_mul_ps(_mm256_broadcast_ss(d32 + c), _mm256_broadcast_ss(xd + c)) : _mm256_set1_ps(so((const uint8_t *)(d16 + c)) * xd[c]);
            a[j] = _mm256_fmadd_ps(h, _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(z, _mm256_load_si256((const __m256i *)(xa + 32 * c)), s)), a[j]); }
    return hsum256_ps_qk(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
}
int main() {
    std::mt19937 r(1); std::normal_distribution<float> g; alignas(64) static uint8_t W[M * K / 32 * 34]; alignas(64) static float x[K], wf[K]; alignas(64) static BlockQ8_0 xq[K / 32];
    for (int b = 0; b < M * K / 32; ++b) { float v[32], mx = 0; for (float &t : v) mx = std::max(mx, std::fabs(t = g(r))); const uint16_t u = gguf_f32_to_f16(mx / 127); std::memcpy(W + 34 * b, &u, 2); for (int i = 0; i < 32; ++i) W[34 * b + 2 + i] = uint8_t(int8_t(std::lrintf(v[i] * 127 / mx))); }
    for (float &t : x) t = g(r); quantize_row_q8_0_fast(x, xq, K); (void)wf; Dem D; float goc = 0;
    auto do_ = [&](const char *ten, auto f) {
        double ck = 1e18, le = 0, ns = 1e18, cg[5] = {}; float y = 0; const int N = 400;
        for (int i = 0; i < 60; ++i) { uint64_t g0[5]; for (int j = 0; j < 5; ++j) g0[j] = D.cong(j); const uint64_t l0 = D.lenh(), c0 = D.chu_ky(); const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < N; ++k) for (int m = 0; m < M; ++m) { y = f(W + m * (K / 32 * 34)); asm volatile("" ::"x"(y) : "memory"); }
            const double t = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count(); const uint64_t c = D.chu_ky() - c0; if (double(c) < ck) { ck = double(c); le = double(D.lenh() - l0); for (int j = 0; j < 5; ++j) cg[j] = double(D.cong(j) - g0[j]); } ns = std::min(ns, t); }
        const double n = double(N) * M * K / 32; if (goc == 0) goc = y;
        std::printf("%-24s| %8.2f chu kỳ/khối | %7.1f lệnh/khối | %7.2f tỉ phép nhân/s | cổng 0, 1, 5, đọc: %5.2f %5.2f %5.2f %5.2f | đọc cắt dòng %4.2f | y = %.4f\n", ten, ck / n, le / n, 32 * n / ns, cg[0] / n, cg[1] / n, cg[2] / n, cg[3] / n, cg[4] / n, y);
    };
    do_("so_thuc", [&](const uint8_t *w) { return thuc(w, x); });
    do_("so_nguyen", [&](const uint8_t *w) { return nguyen(w, xq); });
    do_("so_nguyen_gcc", [&](const uint8_t *w) { return nguyen_gcc(w, xq); });
    do_("avx2_thuc", [&](const uint8_t *w) { return vec_dot_q8_0_avx2(w, x, K); });
    do_("avx2_maddubs_2", [&](const uint8_t *w) { return n256<2, false>(w, xq); });
    do_("vnni_1", [&](const uint8_t *w) { return n256<1, true>(w, xq); });
    do_("vnni_2", [&](const uint8_t *w) { return n256<2, true>(w, xq); });
    do_("vnni_4", [&](const uint8_t *w) { return n256<4, true>(w, xq); });
    do_("engine", [&](const uint8_t *w) { return vec_dot_q8_0_q8_0_vnni(w, xq, K); });
    do_("tra_bang", [&](const uint8_t *w) { return moi::dot_q8_0_bang(w, xq, K); });
    alignas(64) static int8_t q[M * K], xs[K]; alignas(64) static uint8_t xa[K]; static uint16_t d16[M * K / 32]; static float d32[M * K / 32], xd[K / 32];
    for (int b = 0; b < M * K / 32; ++b) { std::memcpy(d16 + b, W + 34 * b, 2); d32[b] = gguf_f16_to_f32(d16[b]); std::memcpy(q + 32 * b, W + 34 * b + 2, 32); }
    for (int b = 0; b < K / 32; ++b) { xd[b] = xq[b].d; std::memcpy(xs + 32 * b, xq[b].qs, 32); std::memcpy(xa + 32 * b, xq[b].aqs, 32); }
    do_("can_le", [&](const uint8_t *w) { const long m = (w - W) / (K / 32 * 34); return can_le<false>(q + m * K, d16 + m * K / 32, d32 + m * K / 32, xs, xa, xd); });
    do_("can_le_fp32", [&](const uint8_t *w) { const long m = (w - W) / (K / 32 * 34); return can_le<true>(q + m * K, d16 + m * K / 32, d32 + m * K / 32, xs, xa, xd); });
    do_("dich_128", [&](const uint8_t *w) { return moi::dot_q8_0_dich(w, xq, K); });
    do_("dich_128_512", [&](const uint8_t *w) { return moi::dot_q8_0_512(w, xq, K); });
}
