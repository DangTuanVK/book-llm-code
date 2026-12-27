// So logit của hai cách tính khối MoE trên cùng chuỗi token. Dùng: doi_chieu MÔ_HÌNH ENGRAM VĂN_BẢN SỐ_TOKEN
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <fstream>
using namespace n100;
int main(int, char **a) {
    GgufModelFile g; g.open_and_parse(a[1]); static Qwen4MoeRuntime rt; rt.load_native(g, a[2], 24, 2048); rt.use_1bit_lm_head = false; std::ifstream f(a[3]); std::string d; std::getline(f, d); auto m = g.encode(d.substr(d.find('\t') + 1)); const int n = std::min<int>(std::atoi(a[4]), m.size()); std::vector<float> goc; std::size_t khac = 0;
    for (int k = 0; k < 2; ++k) { moe_kieu = k; rt.reset_state(); for (int i = 0; i < n; ++i) { rt.forward_token(m[i], i, true); const float *l = rt.logits.data(); if (!k) goc.insert(goc.end(), l, l + rt.vocab_size); else for (int v = 0; v < rt.vocab_size; ++v) khac += std::memcmp(&goc[std::size_t(i) * rt.vocab_size + v], l + v, 4) != 0; } }
    std::printf("%d token, %zu logit, số logit khác nhau: %zu\n", n, goc.size(), khac);
}
