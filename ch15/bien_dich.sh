#!/bin/bash
# Dùng: bien_dich.sh THƯ_MỤC_ĐÍCH   (cần GCC 13)
set -e; cd "$(dirname "$0")"; O=$1; C="-std=c++20 -O3 -march=icelake-server -fopenmp -I../../code-llm/dynamic-engram-engine/src"
for t in truy_hoi ghep_kv engram_delta; do g++ $C -o "$O/$t" $t.cpp -ldl -lpthread & done; wait
