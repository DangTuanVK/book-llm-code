// Mã hóa từng dòng của đầu vào chuẩn bằng tokenizer của llama.cpp, chỉ nạp từ vựng.
#include "llama.h"
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
int main(int argc, char **argv) {
    llama_log_set([](ggml_log_level l, const char *s, void *) { if (l == GGML_LOG_LEVEL_ERROR) std::cerr << s; }, nullptr);
    auto p = llama_model_default_params(); p.vocab_only = true;
    // Mô hình chia thành nhiều tệp: các tham số sau argv[1] là những tệp còn lại.
    llama_model *m = argc > 2 ? llama_model_load_from_splits(const_cast<const char **>(argv + 1), argc - 1, p)
                              : llama_model_load_from_file(argv[1], p);
    if (!m) { std::cerr << "khong nap duoc\n"; return 1; }
    const llama_vocab *v = llama_model_get_vocab(m);
    std::string s; double giay = 0;
    while (std::getline(std::cin, s)) {
        std::vector<llama_token> t(s.size() + 8);
        const auto t0 = std::chrono::steady_clock::now();
        const int n = llama_tokenize(v, s.data(), (int)s.size(), t.data(), (int)t.size(), false, false);
        giay += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (int i = 0; i < n; ++i) std::cout << t[i] << ' ';
        std::cout << '\n';
    }
    std::cerr << giay * 1e3 << " ms\n";
    llama_model_free(m);
}
