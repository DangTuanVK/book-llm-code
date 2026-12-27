#!/bin/bash
# Lần theo dequant_row_q4_k của dee trên một khối thật. Dùng: lan_theo.sh TỆP.gguf VỊ_TRÍ
cd "$(dirname "$0")"; T=$(mktemp -d); D=../../code-llm/dynamic-engram-engine/src
cat > $T/m.cpp <<'C'
#include "kernel_gguf_qk.hpp"
#include <cstdio>
#include <cstdlib>
int main(int, char **a) { std::FILE *f = std::fopen(a[1], "rb"); std::fseek(f, std::atol(a[2]), SEEK_SET); uint8_t b[144]; if (std::fread(b, 1, 144, f) != 144) return 1; float w[256]; n100::dequant_row_q4_k(b, w, 256); std::printf("w[0..3] = %.6f %.6f %.6f %.6f\n", w[0], w[1], w[2], w[3]); }
C
g++ -std=c++20 -O0 -g -march=icelake-server -fopenmp -I$D -o $T/m $T/m.cpp
N=$(awk '/inline void dequant_row_q4_k/{f=1} f&&/is \+= 2;/{print NR; exit}' $D/kernel_gguf_qk.hpp)
cat > $T/l <<G
break kernel_gguf_qk.hpp:$N
commands
silent
printf "j = %3d: d1 = %.6f, m1 = %.6f, d2 = %.6f, m2 = %.6f, q[0] = 0x%02x\n", j, d1, m1, d2, m2, q[0]
continue
end
run $1 $2
G
gdb -batch -x $T/l $T/m 2>&1 | grep -aE '^j =|^w\['; rm -r $T
