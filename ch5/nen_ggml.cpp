// Nén các khối đầu của một tệp BF16 bằng ggml. Dùng: nen_ggml GỐC.bf16 RA.bin SỐ_KHỐI
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int, char **a) {
    const int n = std::atoi(a[3]); std::vector<ggml_bf16_t> g(256 * n); std::vector<float> x(256 * n); std::vector<char> o(144 * n);
    std::FILE *f = std::fopen(a[1], "rb"); if (std::fread(g.data(), 512, n, f) != (size_t)n) return 1;
    ggml_bf16_to_fp32_row(g.data(), x.data(), 256 * n); ggml_quantize_chunk(GGML_TYPE_Q4_K, x.data(), o.data(), 0, n, 256, nullptr);
    f = std::fopen(a[2], "wb"); std::fwrite(o.data(), 144, n, f); std::fclose(f);
}
