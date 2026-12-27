// Mã hóa từng dòng của đầu vào chuẩn bằng tokenizer gốc của dynamic-engram-engine.
#include "qwen25_gguf_tokenizer.hpp"
#include <chrono>
#include <iostream>
int main(int argc, char **argv) {
    (void)argc;
    n100::GgufModelFile g; g.open_and_parse(argv[1]);
    std::vector<std::string> dong; std::string s; std::size_t byte = 0, tok = 0;
    while (std::getline(std::cin, s)) { byte += s.size(); dong.push_back(s); }
    for (int lan = 0; lan < 2; ++lan) {   // lần 1: bộ nhớ đệm mảnh rỗng; lần 2: đã đầy
        tok = 0; const auto t0 = std::chrono::steady_clock::now();
        for (const auto &x : dong) tok += g.encode(x).size();
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << "lan " << lan + 1 << ": " << byte << " byte, " << tok << " token, " << t * 1e3 << " ms, " << byte / t / 1e6 << " MB/s\n";
    }
    for (const auto &x : dong) { for (int32_t i : g.encode(x)) std::cout << i << ' '; std::cout << '\n'; }
}
