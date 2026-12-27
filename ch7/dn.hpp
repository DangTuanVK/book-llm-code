// Vòng hồi quy Gated DeltaNet của sách, viết theo cùng thứ tự phép tính với engine, có các tùy chọn để thử nghiệm.
#pragma once
#include "qwen4_moe_runtime.hpp"
#include <vector>
namespace n100 {
constexpr int VH = 32, KH = 16, DH = 128, SS = DH * DH, TANG = 30;
struct Kieu { bool fp32 = false, khong_quen = false, hebb = false, beta_1 = false, tinh = false; int dat_lai = 0; };
inline float he_so_quen(const LanDn &d, int v) { const float a = d.ba[VH + v] + d.dt[v]; return std::exp(d.a[v] * (a > 20.0f ? a : std::log1p(std::exp(a)))); }
// Một token của một đầu: S <- lam S + delta k^T, o = S q. T là kiểu lưu trạng thái: uint16_t (FP16) hoặc float.
template <class T> inline __m256 nap(const T *p) { if constexpr (sizeof(T) == 2) return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p))); else return _mm256_loadu_ps(p); }
template <class T> inline void ghi(T *p, __m256 v) { if constexpr (sizeof(T) == 2) _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)); else _mm256_storeu_ps(p, v); }
template <class T> inline void buoc(T *S, const float *q, const float *k, const float *v, float beta, float lam, bool hebb, float *o) {
    const __m256 vl = _mm256_set1_ps(lam); alignas(32) float t[DH];
    for (int r = 0; r < DH; ++r) {
        T *Sr = S + r * DH; __m256 m = _mm256_setzero_ps();
        for (int c = 0; c < DH; c += 8) { const __m256 s = _mm256_mul_ps(nap(Sr + c), vl); _mm256_store_ps(t + c, s); m = _mm256_fmadd_ps(s, _mm256_loadu_ps(k + c), m); }
        const __m256 d = _mm256_set1_ps(beta * (v[r] - (hebb ? 0.0f : hsum256_ps_qk(m)))); __m256 a = _mm256_setzero_ps();
        for (int c = 0; c < DH; c += 8) { const __m256 s = _mm256_fmadd_ps(d, _mm256_loadu_ps(k + c), _mm256_load_ps(t + c)); ghi(Sr + c, s); a = _mm256_fmadd_ps(s, _mm256_loadu_ps(q + c), a); }
        o[r] = hsum256_ps_qk(a);
    }
}
inline void ra(const LanDn &d, int v) { float *o = d.o + v * DH; q4_rms_norm_vec(o, d.norm, o, DH, d.eps); for (int r = 0; r < DH; ++r) o[r] *= q4_sigmoid(d.z[v * DH + r]); }
} // namespace n100
