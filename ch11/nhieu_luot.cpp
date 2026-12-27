// Thời gian khối MoE khi xử lý cùng chuỗi token nhiều lượt trong một tiến trình: lượt đầu phải gắn các trang của tệp ánh xạ. Dùng: nhieu_luot MÔ_HÌNH ENGRAM VĂN_BẢN SỐ_LUỒNG
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <fstream>
#include <sys/resource.h>
using namespace n100;
int main(int, char **a) {
    GgufModelFile g; g.open_and_parse(a[1]); static Qwen4MoeRuntime rt; rt.load_native(g, a[2], std::atoi(a[4]), 2048); std::ifstream f(a[3]); std::string d; std::getline(f, d); auto m = g.encode(d.substr(d.find('\t') + 1)); m.resize(std::min<std::size_t>(m.size(), 160));
    for (int k = 0; k < 6; ++k) { moe_kieu = k % 2; rusage r; getrusage(RUSAGE_SELF, &r); const long l0 = r.ru_minflt; double t = 0, dn = 0; rt.reset_state(); if (k < 2 && k) std::printf("# từ đây các trang đã được gắn\n");
        for (std::size_t i = 0; i < m.size(); ++i) { const auto s = rt.forward_token(m[i], int(i), true); t += s.moe_cpu_ms; dn += s.hc_ms; } getrusage(RUSAGE_SELF, &r);
        std::printf("lượt %d | hai pha %d | MoE %.2f ms/token | Gated Residual %.2f | %.0f lỗi trang nhẹ mỗi token\n", k + 1, moe_kieu, t / m.size(), dn / m.size(), double(r.ru_minflt - l0) / m.size()); }
}
