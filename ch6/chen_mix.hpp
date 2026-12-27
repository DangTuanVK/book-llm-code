// Thay qwen4_hc_mix và qwen4_hc_combine trong engine bằng hai hàm của sách mà không sửa mã nguồn của engine:
// nạp qwen4_kernels.hpp trước, đổi tên bằng macro, rồi mới nạp qwen4_moe_runtime.hpp.
#pragma once
#include "qwen25_gguf_tokenizer.hpp"
#include "qwen4_kernels.hpp"
#include <functional>
namespace n100 {
struct LanTron {            // một lần trộn: con trỏ chỉ có hiệu lực trong lúc gọi
    int k;                  // 2*tầng, +1 nếu trước MoE; 80 là lần trộn cuối
    const float *R, *xn; float *gate, *s, *x;
};
inline std::function<void(LanTron &)> khi_co_cong;   // sau khi có cổng (đã qua sigmoid) và s, trước khi cộng
inline std::function<void(LanTron &)> khi_xong;      // sau khi có x
inline std::function<void(int, const float *, const float *, const float *)> khi_chen;  // k, R trước khi chèn, y, s
inline std::function<const float *(const float *)> doi_R;
inline bool dung_goc = false; inline int dem_k = 0;

inline void mix_sach(const float *R, const float *wn, const uint8_t *wdi, uint32_t tdi, const uint8_t *wd, uint32_t td, const uint8_t *wu, uint32_t tu,
                     const uint8_t *wi, uint32_t ti, int d, int h, int r, float eps, float *x, float *s, int nt) {
    const int k = s ? dem_k : 80;
    if (dung_goc) { qwen4_hc_mix(R, wn, wdi, tdi, wd, td, wu, tu, wi, ti, d, h, r, eps, x, s, nt); return; }
    alignas(32) static float xn[8192], g[8192], li[260], lo[256];
    if (doi_R) R = doi_R(R);
    for (int c = 0; c < h; ++c) q4_rms_norm_vec(R + c * d, wn + c * d, xn + c * d, d, eps);
    gemv_ggml_avx2(wdi ? wdi : wd, wdi ? tdi : td, xn, li, wdi ? r + h : r, h * d, nt);
    for (int i = 0; i < r; ++i) lo[i] = q4_silu(li[i] * 0.25f);
    if (s) for (int c = 0; c < h; ++c) s[c] = li[r + c] * 0.25f;
    gemv_ggml_avx2(wu, tu, lo, g, h * d, r, nt);
    for (int i = 0; i < h * d; ++i) g[i] = q4_sigmoid(g[i]);
    LanTron l{k, R, xn, g, s, x};
    if (khi_co_cong) khi_co_cong(l);
    for (int i = 0; i < d; ++i) { float a = 0; for (int c = 0; c < h; ++c) a += xn[c * d + i] * g[c * d + i]; x[i] = a * 0.25f; }
    if (khi_xong) khi_xong(l);
}
inline void combine_sach(float *R, const float *y, const float *s, int d, int h) {
    if (khi_chen) khi_chen(dem_k, R, y, s);
    qwen4_hc_combine(R, y, s, d, h);
    ++dem_k;
}
} // namespace n100
#define qwen4_hc_mix mix_sach
#define qwen4_hc_combine combine_sach
#include "qwen4_moe_runtime.hpp"
#undef qwen4_hc_mix
#undef qwen4_hc_combine
