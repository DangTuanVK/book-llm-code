// Một hàng Q8_0 gồm hai khối, lặp lại tám cặp số của khoi_32.py, để lần theo bằng gdb.
#include "kernel_gguf_qk.hpp"
#include <cstdio>
int main() {
    const int w[8] = {5, -2, 1, 7, -4, 3, -1, 4}; const float x[8] = {42, -85, 21, 42, 85, -42, 127, 21}; uint8_t W[68]; float X[64]; const uint16_t d = n100::gguf_f32_to_f16(0.0625f);
    for (int b = 0; b < 2; ++b) { std::memcpy(W + 34 * b, &d, 2); for (int i = 0; i < 32; ++i) { W[34 * b + 2 + i] = uint8_t(w[i % 8]); X[32 * b + i] = 0.01f * x[i % 8]; } }
    n100::BlockQ8_0 q[2]; n100::quantize_row_q8_0_fast(X, q, 64); std::printf("y = %.6f\n", n100::vec_dot_q8_0_q8_0_vnni(W, q, 64));
}
