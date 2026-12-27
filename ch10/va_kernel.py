"""Tạo thư mục chứa các tệp đầu của engine, trong đó gemv_ggml_avx2 hỏi hàm kernel_thay trước. Dùng: va_kernel.py NGUỒN ĐÍCH [RUNTIME_THAY]
Kho mã gốc không bị sửa. Biến môi trường KERNEL_MOI chọn các kernel của kernel_moi.hpp, ví dụ KERNEL_MOI=q4,q5,q6,bf16."""
import os, pathlib, sys
S, D = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True)
for h in S.glob("*.h*"):
    p = D / h.name; p.unlink(missing_ok=True)
    if h.name != "kernel_gguf_qk.hpp" and not (len(sys.argv) > 3 and h.name == "qwen4_moe_runtime.hpp"): os.symlink(h, p)
if len(sys.argv) > 3: os.symlink(pathlib.Path(sys.argv[3]).resolve(), D / "qwen4_moe_runtime.hpp")
p = D / "kernel_moi.hpp"; p.unlink(missing_ok=True); os.symlink(pathlib.Path(__file__).resolve().parent / "kernel_moi.hpp", p)
s = (S / "kernel_gguf_qk.hpp").read_text(); a = "inline void gemv_ggml_avx2(const uint8_t *w_base, uint32_t ggml_type, const float *x, float *y, int M, int K, int num_threads) {\n"; assert s.count(a) == 1
s = s.replace(a, "bool kernel_thay(const uint8_t *w, uint32_t kieu, const float *x, float *y, int M, int K, int T);\n" + a + "    if (kernel_thay(w_base, ggml_type, x, y, M, K, num_threads)) return;\n")
(D / "kernel_gguf_qk.hpp").write_text(s + r'''
#include "kernel_moi.hpp"
#include <cstdlib>
namespace n100 {
inline int kernel_chon = [] { const char *e = std::getenv("KERNEL_MOI"); const std::vector<std::pair<const char *, int>> t{{"q4", 1}, {"q5", 2}, {"q6", 4}, {"bf16", 8}}; int m = 0; if (e) for (auto &p : t) if (std::strstr(e, p.first)) m |= p.second; return m; }();
inline double lech_max[2]; inline long so_hang[2];
template <class F> inline void moi_hang(const uint8_t *w, std::size_t rb, float *y, int M, int T, F f) {
    #pragma omp parallel for schedule(static) num_threads(T) if (T > 1 && M >= 16)
    for (int m = 0; m < M; ++m) y[m] = f(w + m * rb);
}
inline bool kernel_thay(const uint8_t *w, uint32_t kieu, const float *x, float *y, int M, int K, int T) {
    const std::size_t rb = ggml_row_bytes(kieu, K);
    static thread_local bool trong = false; if (trong) return false;   // lần gọi lại để lấy kết quả của kernel gốc
    if ((kernel_chon & 48) && (kieu == 12 || kieu == 13)) {   // 16: kernel gốc cộng nhiễu cỡ sai số làm tròn; 32: kernel gốc, đồng thời so với kernel mới
        trong = true; gemv_ggml_avx2(w, kieu, x, y, M, K, T); trong = false; double nx = 0; for (int k = 0; k < K; ++k) nx += double(x[k]) * x[k];
        if (kernel_chon & 16) { static uint32_t h = 1; for (int m = 0; m < M; ++m) { h = h * 1664525u + 1013904223u; y[m] *= (h >> 31) ? 1 + 0x1p-23f : 1 - 0x1p-23f; } return true; }
        const moi::X32 X(x, K); std::vector<float> h(K); for (int m = 0; m < M; m += 37) { const float z = kieu == 12 ? moi::dot_q45_k<12>(w + m * rb, X, K) : moi::dot_q45_k<13>(w + m * rb, X, K); dequant_row_ggml(w + m * rb, kieu, h.data(), K); double nw = 0; for (float v : h) nw += double(v) * v;
            const double e = std::fabs(double(z) - y[m]) / std::sqrt(nw * nx + 1e-300); lech_max[kieu - 12] = std::max(lech_max[kieu - 12], e); ++so_hang[kieu - 12]; } return true; }
    if (kieu == 12 && (kernel_chon & 1)) { const moi::X32 X(x, K); moi_hang(w, rb, y, M, T, [&](const uint8_t *p) { return moi::dot_q45_k<12>(p, X, K); }); return true; }
    if (kieu == 13 && (kernel_chon & 2)) { const moi::X32 X(x, K); moi_hang(w, rb, y, M, T, [&](const uint8_t *p) { return moi::dot_q45_k<13>(p, X, K); }); return true; }
    if (kieu == 14 && (kernel_chon & 4)) { BlockQ8_0 q[512]; quantize_row_q8_0_fast(x, q, K); moi_hang(w, rb, y, M, T, [&](const uint8_t *p) { return moi::dot_q6_k_q8_0(p, q, K); }); return true; }
    if (kieu == 30 && (kernel_chon & 8) && K % 64 == 0) { moi_hang(w, rb, y, M, T, [&](const uint8_t *p) { return moi::dot_bf16(p, x, K); }); return true; }
    return false;
}
}
''')
