#!/bin/bash
# Chạy dee với một prompt và ghi lại vector x của các phép nhân dùng những vùng tệp đã chọn.
# Dùng: ghi_dau_vao.sh THƯ_MỤC_LÀM_VIỆC THƯ_MỤC_MÔ_HÌNH
set -e; cd "$(dirname "$0")"; W=$1; Q=$2; F=$(ls $Q/UD-Q4_K_M/*.gguf); D=../../code-llm/dynamic-engram-engine
rm -rf $W/dee_ghi; mkdir -p $W/dee_ghi; cp -r $D/src $D/tools $W/dee_ghi/; python3.11 vung.py $F > $W/vung.txt
python3.11 - $W/dee_ghi/src/kernel_gguf_qk.hpp <<'P'
import sys
p = sys.argv[1]; s = open(p).read(); a = "inline void gemv_ggml_avx2(const uint8_t *w_base, uint32_t ggml_type, const float *x, float *y, int M, int K, int num_threads) {\n"
assert s.count(a) == 1
ghi = r'''
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
struct GhiX { unsigned long a, b; std::string ten; };
inline void ghi_x(const uint8_t *w, const float *x, int M, int K) {
    static std::vector<GhiX> vung; static std::FILE *ra = nullptr; static unsigned long lo = 0, hi = 0; static bool xong = false;
    if (!xong) {
        xong = true; ra = std::fopen(std::getenv("GHI_RA"), "wb");
        std::FILE *f = std::fopen(std::getenv("GHI_VUNG"), "r"); char t[64]; unsigned long a, b; int k, c, h;
        while (std::fscanf(f, "%63s %lu %lu %d %d %d", t, &a, &b, &k, &c, &h) == 6) vung.push_back({a, b, t});
        std::fclose(f); f = std::fopen("/proc/self/maps", "r"); char d[1024];
        while (std::fgets(d, sizeof d, f)) if (std::strstr(d, "00001-of-00002.gguf")) { std::sscanf(d, "%lx-%lx", &lo, &hi); break; }
        std::fclose(f);
    }
    const unsigned long u = reinterpret_cast<unsigned long>(w); if (u < lo || u >= hi) return;
    for (const auto &v : vung) if (u - lo >= v.a && u - lo < v.b) { const long m[3] = {static_cast<long>(u - lo), M, K}; std::fwrite(m, 8, 3, ra); std::fwrite(x, 4, K, ra); std::fflush(ra); }
}
'''
open(p, "w").write(s.replace(a, "} // namespace n100\n" + ghi + "namespace n100 {\n" + a + "    ghi_x(w_base, x, M, K);\n"))
P
g++ -std=c++20 -O3 -march=icelake-server -fopenmp -I$W/dee_ghi/src -o $W/dee_ghi/dee $W/dee_ghi/tools/dynamic_engram_cli.cpp -ldl -lpthread
GHI_VUNG=$W/vung.txt GHI_RA=$W/x.bin OMP_PROC_BIND=close OMP_PLACES="{0}:24:2" taskset -c 0-94:2 $W/dee_ghi/dee $F --engram $Q/engram/*.gguf_file --native --threads 24 --no-igpu --temp 0 --gen 300 --prompt "Explain how the Linux page cache works, then write a short C program that uses mmap." 2>&1 | grep -a 'BEST'
ls -l $W/x.bin
