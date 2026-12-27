#!/bin/bash
# Dùng: bien_dich.sh THƯ_MỤC_ĐÍCH   (cần GCC 13)
set -e; cd "$(dirname "$0")"; O=$1; D=../../code-llm/dynamic-engram-engine; C="-std=c++20 -O3 -march=icelake-server -fopenmp"
python3.11 va_moe.py $D/src "$O/va"
for t in rao moe_song nhieu_vector numa doc_dia kiem_io nut_trang; do g++ $C -I$D/src -o "$O/$t" $t.cpp -lpthread & done
g++ $C -I"$O/va" -o "$O/dee_moe" $D/tools/dynamic_engram_cli.cpp -ldl -lpthread & g++ $C -I"$O/va" -o "$O/doi_chieu" doi_chieu.cpp -ldl -lpthread & g++ $C -I"$O/va" -o "$O/nhieu_luot" nhieu_luot.cpp -ldl -lpthread & wait
