// Thời gian phép nhân 512 x 2.048 của bộ chỉ mục trên một luồng: trọng số BF16 (như trong tệp GGUF) và Q8_0.
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <random>
using namespace n100;
int main() {
    constexpr int M = 512, K = 2048; std::mt19937 r(1); std::normal_distribution<float> g; std::vector<uint16_t> b(M * K); for (auto &v : b) { const float x = g(r); uint32_t u; std::memcpy(&u, &x, 4); v = uint16_t(u >> 16); }
    std::vector<uint8_t> q(std::size_t(M) * K / 32 * 34); for (std::size_t i = 0; i < q.size(); i += 34) { const uint16_t s = gguf_f32_to_f16(0.01f); std::memcpy(&q[i], &s, 2); for (int j = 2; j < 34; ++j) q[i + j] = uint8_t(r()); }
    AlignedBuffer<float> x(K, false), y(M, false); for (int i = 0; i < K; ++i) x.data()[i] = g(r);
    for (int t : {30, 8}) { std::vector<double> v; for (int i = 0; i < 300; ++i) { const double a = Qwen4MoeRuntime::now_ms(); gemv_ggml_avx2(t == 30 ? (const uint8_t *)b.data() : q.data(), t, x.data(), y.data(), M, K, 1); v.push_back(Qwen4MoeRuntime::now_ms() - a); } std::sort(v.begin(), v.end()); std::printf("%s: %.3f ms (trung vị của 300 lần), %.2f GB/s\n", t == 30 ? "BF16" : "Q8_0", v[150], (t == 30 ? 2.0 * M * K : 34.0 * M * K / 32) / v[150] / 1e6); }
}
