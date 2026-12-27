#!/bin/bash
# Biên dịch bản gốc của dee kèm thông tin gỡ lỗi. Cờ giống CMakeLists.txt, chỉ đổi -march cho CPU có AVX512-VNNI.
# Bản để lần theo lời gọi: DEE_OPT="-O1 -fno-inline" ./bien_dich.sh TỆP
set -e; cd "$(dirname "$0")/../../code-llm/dynamic-engram-engine"
g++ -std=c++20 ${DEE_OPT:--O3} -g -march=${DEE_MARCH:-icelake-server} -fopenmp -Isrc -o "${1:?tệp đích}" tools/dynamic_engram_cli.cpp -ldl -lpthread
