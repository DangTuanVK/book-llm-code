// Các kernel viết thêm cho chương 10: Q8_0 (dịch 128, 512 bit, tra bảng hệ số), Q4_K và Q5_K tách hệ số cùng lúc, Q6_K với x theo khối 32, BF16.
#pragma once
#include "kernel_gguf_qk.hpp"
namespace moi {
using namespace n100;
// Q8_0 x Q8_0: đổi dấu bit cao của w (cộng 128) để w thành không dấu, trừ lại 128 S; dùng bias_q4 = -8 dx S có sẵn.
inline float dot_q8_0_dich(const uint8_t *w, const BlockQ8_0 *xq, int K) noexcept {
    const __m256i lat = _mm256_set1_epi8(char(0x80)), khong = _mm256_setzero_si256(); __m256 a[4] = {}; float bu = 0;
    for (int b = 0; b < K / 32; b += 4)
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const uint8_t *p = w + 34 * (b + j); const BlockQ8_0 &x = xq[b + j]; uint16_t u; std::memcpy(&u, p, 2); const float d = _cvtsh_ss(u);
            const __m256i t = _mm256_dpbusd_epi32(khong, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p + 2)), lat), _mm256_loadu_si256((const __m256i *)x.qs));
            a[j] = _mm256_fmadd_ps(_mm256_set1_ps(d * x.d), _mm256_cvtepi32_ps(t), a[j]); bu += d * x.bias_q4;
        }
    return hsum256_ps_qk(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]))) + 16 * bu;
}
// Như trên, hai khối trong một thanh ghi 512 bit.
inline float dot_q8_0_512(const uint8_t *w, const BlockQ8_0 *xq, int K) noexcept {
    const __m512i lat = _mm512_set1_epi8(char(0x80)); __m512 a[2] = {}; float bu = 0;
    auto hai = [](const void *p, const void *q) { return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)p)), _mm256_loadu_si256((const __m256i *)q), 1); };
    for (int c = 0; c < K / 32; c += 4)
        #pragma GCC unroll 2
        for (int j = 0; j < 2; ++j) {
            const int b = c + 2 * j; const uint8_t *p = w + 34 * b; uint16_t u, v; std::memcpy(&u, p, 2); std::memcpy(&v, p + 34, 2); const float d = _cvtsh_ss(u), e = _cvtsh_ss(v);
            const __m512i t = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(hai(p + 2, p + 36), lat), hai(xq[b].qs, xq[b + 1].qs));
            const __m512 s = _mm512_insertf32x8(_mm512_set1_ps(d * xq[b].d), _mm256_set1_ps(e * xq[b + 1].d), 1);
            a[j] = _mm512_fmadd_ps(s, _mm512_cvtepi32_ps(t), a[j]); bu += d * xq[b].bias_q4 + e * xq[b + 1].bias_q4;
        }
    return _mm512_reduce_add_ps(_mm512_add_ps(a[0], a[1])) + 16 * bu;
}
// Q8_0 như engine, nhưng hệ số FP16 lấy từ bảng 65.536 số thực (chỉ dùng cổng đọc), bốn tổng riêng.
inline const float *bang_f16() { static const std::vector<float> t = [] { std::vector<float> v(65536); for (int i = 0; i < 65536; ++i) v[i] = gguf_f16_to_f32(uint16_t(i)); return v; }(); return t.data(); }
inline float dot_q8_0_bang(const uint8_t *w, const BlockQ8_0 *xq, int K) noexcept {
    static const float *T = bang_f16(); const __m256i khong = _mm256_setzero_si256(), m = _mm256_set1_epi8(-127); __m256 a[4] = {};
    for (int b = 0; b < K / 32; b += 4)
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const uint8_t *p = w + 34 * (b + j); const BlockQ8_0 &x = xq[b + j]; uint16_t u; std::memcpy(&u, p, 2);
            const __m256i s = _mm256_sign_epi8(_mm256_max_epi8(_mm256_loadu_si256((const __m256i *)(p + 2)), m), _mm256_loadu_si256((const __m256i *)x.qs));
            const __m256 t = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(khong, _mm256_loadu_si256((const __m256i *)x.aqs), s));
            a[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_broadcast_ss(T + u), _mm256_broadcast_ss(&x.d)), t, a[j]);
        }
    return hsum256_ps_qk(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
}
// x theo khối 32 kèm hai dãy bước và mức bù, mỗi dãy tám số cho một khối lớn, để nhân hệ số cả tám khối con cùng lúc.
struct X32 { BlockQ8_0 q[512]; float d[512], b[512]; X32(const float *x, int K) { quantize_row_q8_0_fast(x, q, K); for (int i = 0; i < K / 32; ++i) { d[i] = q[i].d; b[i] = 0.125f * q[i].bias_q4; } } };
// Q4_K (KIEU = 12) và Q5_K (KIEU = 13) x Q8_0: tách 16 hệ số 6 bit bằng ba từ 32 bit, đổi sang số thực trong hai lệnh.
template <int KIEU> inline float dot_q45_k(const uint8_t *w, const X32 &X, int K) noexcept {
    constexpr int BYTE = KIEU == 12 ? 144 : 176; const __m256i m4 = _mm256_set1_epi8(15), khong = _mm256_setzero_si256(), m16 = _mm256_set1_epi8(16); __m256 a[4] = {}, bu = _mm256_setzero_ps(); alignas(32) float h[8];
    for (int b = 0; b < K / 256; ++b) {
        const uint8_t *p = w + BYTE * b; uint32_t t[3]; std::memcpy(t, p + 4, 12); const __m128 dd = _mm_cvtph_ps(_mm_loadu_si32(p)); const BlockQ8_0 *x = X.q + 8 * b;
        const uint64_t s = (t[0] & 0x3f3f3f3fu) | uint64_t((t[2] & 0x0f0f0f0fu) | ((t[0] >> 6 & 0x03030303u) << 4)) << 32, n = (t[1] & 0x3f3f3f3fu) | uint64_t((t[2] >> 4 & 0x0f0f0f0fu) | ((t[1] >> 6 & 0x03030303u) << 4)) << 32;
        _mm256_store_ps(h, _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(s)))), _mm256_broadcastss_ps(dd)), _mm256_loadu_ps(&X.d[8 * b])));
        bu = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(n)))), _mm256_broadcastss_ps(_mm_movehdup_ps(dd))), _mm256_loadu_ps(&X.b[8 * b]), bu);
        const __m256i hb = KIEU == 13 ? _mm256_loadu_si256((const __m256i *)(p + 16)) : khong; const uint8_t *q = p + (KIEU == 13 ? 48 : 16);
        #pragma GCC unroll 4
        for (int g = 0; g < 4; ++g) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(q + 32 * g)); __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            if (KIEU == 13) { lo = _mm256_or_si256(lo, _mm256_and_si256(g < 2 ? _mm256_slli_epi16(hb, 4 - 2 * g) : _mm256_srli_epi16(hb, 2 * g - 4), m16)); hi = _mm256_or_si256(hi, _mm256_and_si256(g < 2 ? _mm256_slli_epi16(hb, 3 - 2 * g) : _mm256_srli_epi16(hb, 2 * g - 3), m16)); }
            const __m256i P = _mm256_dpbusd_epi32(khong, lo, _mm256_loadu_si256((const __m256i *)x[2 * g].qs)), Q = _mm256_dpbusd_epi32(khong, hi, _mm256_loadu_si256((const __m256i *)x[2 * g + 1].qs));
            a[g] = _mm256_fmadd_ps(_mm256_broadcast_ss(h + 2 * g), _mm256_cvtepi32_ps(P), a[g]); a[g] = _mm256_fmadd_ps(_mm256_broadcast_ss(h + 2 * g + 1), _mm256_cvtepi32_ps(Q), a[g]);
        }
    }
    return hsum256_ps_qk(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]))) + hsum256_ps_qk(bu);
}
// Q6_K x Q8_0: mỗi khối 32 của x có bước riêng; chuyển dấu của x sang w nên không cần tổng theo nhóm 16.
inline float dot_q6_k_q8_0(const uint8_t *w, const BlockQ8_0 *xq, int K) noexcept {
    const __m256i m4 = _mm256_set1_epi8(15), m2 = _mm256_set1_epi8(48), v32 = _mm256_set1_epi8(32), khong = _mm256_setzero_si256(); __m256 a[4] = {};
    const __m256i doi[4] = {_mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3), _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5), _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7)};
    for (int b = 0; b < K / 256; ++b) {
        const uint8_t *p = w + 210 * b; uint16_t u; std::memcpy(&u, p + 208, 2); const __m256 d = _mm256_set1_ps(_cvtsh_ss(u));
        #pragma GCC unroll 2
        for (int n = 0; n < 2; ++n) {
            const __m256i l0 = _mm256_loadu_si256((const __m256i *)(p + 64 * n)), l1 = _mm256_loadu_si256((const __m256i *)(p + 64 * n + 32)), h = _mm256_loadu_si256((const __m256i *)(p + 128 + 32 * n));
            const __m256 s = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(p + 192 + 8 * n)))));
            const __m256i q[4] = {_mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_and_si256(_mm256_slli_epi16(h, 4), m2)), _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_and_si256(_mm256_slli_epi16(h, 2), m2)),
                                  _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_and_si256(h, m2)), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(h, 2), m2))};
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const BlockQ8_0 &x = xq[8 * b + 4 * n + j]; const __m256i P = _mm256_dpbusd_epi32(khong, _mm256_loadu_si256((const __m256i *)x.aqs), _mm256_sign_epi8(_mm256_sub_epi8(q[j], v32), _mm256_loadu_si256((const __m256i *)x.qs)));
                a[j] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_permutevar8x32_ps(s, doi[j]), _mm256_broadcast_ss(&x.d)), _mm256_cvtepi32_ps(P), a[j]);
            }
        }
    }
    return hsum256_ps_qk(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
}
// BF16 x FP32: nới 16 số thành 32 bit, dịch trái 16, nhân cộng; bốn tổng riêng.
inline float dot_bf16(const uint8_t *w, const float *x, int K) noexcept {
    __m512 a[4] = {};
    for (int k = 0; k < K; k += 64) for (int j = 0; j < 4; ++j)
        a[j] = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w + 2 * k + 32 * j))), 16)), _mm512_loadu_ps(x + k + 16 * j), a[j]);
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
}
}
