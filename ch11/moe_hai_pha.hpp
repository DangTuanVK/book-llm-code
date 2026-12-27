// Khối MoE của một tầng trong MỘT vùng song song: mọi hàng của các ma trận cổng và nội dung, tầng giữa, mọi hàng của các ma trận ra.
#pragma once
#include "kernel_gguf_qk.hpp"
#include <cmath>
#include <omp.h>
namespace moi {
using namespace n100;
struct ViecMoe { const uint8_t *g, *u, *d; uint32_t tg, tu, td; float w; };   // ba ma trận, kiểu dữ liệu và trọng số của một chuyên gia
struct VaoMoe { BlockQ8_0 q[64]; BlockQ8K k[8]; };                             // x đã lượng tử hóa theo hai kiểu khối
inline void nen_vao(const float *x, VaoMoe &v, int K, bool can_k) { quantize_row_q8_0_fast(x, v.q, K); if (can_k) quantize_row_q8_k(x, v.k, K); }
inline float nhan_hang(const uint8_t *w, uint32_t t, const VaoMoe &x, int K) {
    switch (t) { case 8: return vec_dot_q8_0_q8_0_vnni(w, x.q, K); case 12: return vec_dot_q4_k_q8_0_vnni(w, x.q, K); case 13: return vec_dot_q5_k_q8_0_vnni(w, x.q, K);
        case 14: return vec_dot_q6_k_q8_k_vnni(w, x.k, K); case 23: return vec_dot_iq4_xs_q8_0_vnni(w, x.q, K); } std::abort();
}
template <class S> inline void moe_hai_pha(const ViecMoe *v, int n, const float *x, float *ra, int D, int H, int T, S silu) {
    constexpr int KH = 64; const int khoi = H / KH; static thread_local std::vector<float> nho; static thread_local std::vector<VaoMoe> giua; nho.resize(size_t(2) * n * H); giua.resize(n + 1);
    float *a = nho.data(); VaoMoe *z = giua.data(), &vao = z[n]; bool kx = false, kz = false; for (int e = 0; e < n; ++e) { kx |= v[e].tg == 14 || v[e].tu == 14; kz |= v[e].td == 14; } nen_vao(x, vao, D, kx);
    #pragma omp parallel num_threads(T)
    {
        #pragma omp for schedule(static)
        for (int c = 0; c < 2 * n * khoi; ++c) {
            const int e = c / (2 * khoi), nd = c / khoi % 2, r = c % khoi * KH; const uint8_t *w = nd ? v[e].u : v[e].g; const uint32_t t = nd ? v[e].tu : v[e].tg; const size_t rb = ggml_row_bytes(t, D);
            for (int i = r; i < r + KH; ++i) a[(2 * e + nd) * H + i] = nhan_hang(w + i * rb, t, vao, D);
        }
        #pragma omp for schedule(static)
        for (int e = 0; e < n; ++e) {
            float m[2048]; for (int i = 0; i < H; ++i) m[i] = silu(a[2 * e * H + i]) * a[(2 * e + 1) * H + i];
            nen_vao(m, z[e], H, kz);
        }
        #pragma omp for schedule(static)
        for (int c = 0; c < D / 16; ++c) {
            float *y = ra + 16 * c; for (int i = 0; i < 16; ++i) y[i] = 0;
            for (int e = 0; e < n; ++e) { const size_t rb = ggml_row_bytes(v[e].td, H); for (int i = 0; i < 16; ++i) y[i] += v[e].w * nhan_hang(v[e].d + (16 * c + i) * rb, v[e].td, z[e], H); }
        }
    }
}
}
