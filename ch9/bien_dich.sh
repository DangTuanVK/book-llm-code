#!/bin/bash
# Dùng: bien_dich.sh THƯ_MỤC_ĐÍCH [CHƯƠNG_TRÌNH...]
set -e; cd "$(dirname "$0")"; O=$1; shift; [ $# -gt 0 ] || set -- theo_doi sang doc_engram; SRC=../../code-llm/dynamic-engram-engine/src
mkdir -p "$O/va"; for h in $(realpath $SRC)/*.h*; do ln -sfn "$h" "$O/va/"; done; rm -f "$O"/va/qwen4_{kernels,moe_runtime}.hpp   # các tệp đầu khác chỉ liên kết, để mọi #include trỏ về một bản
python3.11 va_runtime.py $SRC "$O/va"
for t in "$@"; do g++ -std=c++20 -O3 -march=icelake-server -fopenmp -I"$O/va" -o "$O/$t" $t.cpp -ldl -lpthread & done; wait
