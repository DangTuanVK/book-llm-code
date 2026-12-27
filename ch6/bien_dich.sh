#!/bin/bash
# Dùng: bien_dich.sh THƯ_MỤC_ĐÍCH [CHƯƠNG_TRÌNH...]
set -e; cd "$(dirname "$0")"; O=$1; shift; [ $# -gt 0 ] || set -- theo_doi toc_do toc_do_lo doi_chieu
for t in "$@"; do g++ -std=c++20 -O3 -march=icelake-server -fopenmp -I../../code-llm/dynamic-engram-engine/src -o "$O/$t" $t.cpp -ldl -lpthread; done
