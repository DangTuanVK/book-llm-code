// Tích vô hướng một hàng Q4_K với vector x thật: từng tổng nguyên, và so với hàm của engine.
// Dùng: tich TỆP.gguf VỊ_TRÍ X.bin
#include "kernel_gguf_qk.hpp"
#include <cstdio>
#include <cstdlib>
int main(int, char **a) {
    const long vt = std::atol(a[2]); std::FILE *f = std::fopen(a[1], "rb"), *g = std::fopen(a[3], "rb"); static uint8_t w[1152]; float x[8192]; long h[3];
    std::fseek(f, vt, SEEK_SET); if (std::fread(w, 1, 1152, f) != 1152) return 1;
    do { if (std::fread(h, 8, 3, g) != 3 || std::fread(x, 4, h[2], g) != (size_t)h[2]) return 1; } while (h[0] < vt || h[0] >= vt + 512 * 1152 * 16l || h[2] != 2048);
    n100::BlockQ8_0 xq[64]; n100::quantize_row_q8_0_fast(x, xq, 2048); float d, dm; double tong = 0;
    for (int b = 0; b < 8; ++b) { const uint8_t *p = w + 144 * b; uint16_t u; memcpy(&u, p, 2); d = n100::gguf_f16_to_f32(u); memcpy(&u, p + 2, 2); dm = n100::gguf_f16_to_f32(u);
        for (int j = 0; j < 8; ++j) { uint8_t sc, mn; n100::gguf_get_scale_min_k4(j, p + 4, sc, mn); int P = 0, S = 0; const auto &X = xq[8 * b + j];
            for (int i = 0; i < 32; ++i) { const int q = p[16 + j / 2 * 32 + i] >> (4 * (j & 1)) & 15; P += q * X.qs[i]; S += X.qs[i]; }
            const double t = X.d * ((double)d * sc * P - (double)dm * mn * S); tong += t;
            if (!b) std::printf("j = %d: s = %2d, m = %2d, dx = %.6f, P = %6d, S = %5d, góp %+.6f\n", j, sc, mn, X.d, P, S, t); } }
    static float wf[2048]; n100::dequant_row_q4_k(w, wf, 2048); double y = 0; for (int i = 0; i < 2048; ++i) y += (double)wf[i] * x[i];
    std::printf("tổng nguyên cả hàng %.6f; hàm của engine %.6f; giải nén, x chính xác %.6f\n", tong, n100::vec_dot_q4_k_q8_0_vnni(w, xq, 2048), y);
}
