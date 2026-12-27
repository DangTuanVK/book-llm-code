#!/bin/bash
# Dùng: bien_dich.sh THƯ_MỤC_ĐÍCH [CHƯƠNG_TRÌNH...]
set -e; cd "$(dirname "$0")"; O=$1; shift; [ $# -gt 0 ] || set -- theo_doi doi_chieu; SRC=../../code-llm/dynamic-engram-engine/src
mkdir -p "$O/va"; python3.11 va_runtime.py $SRC/qwen4_moe_runtime.hpp "$O/va/qwen4_moe_runtime.hpp"
for t in "$@"; do g++ -std=c++20 -O3 -march=icelake-server -fopenmp -I"$O/va" -I$SRC -o "$O/$t" $t.cpp -ldl -lpthread; done
