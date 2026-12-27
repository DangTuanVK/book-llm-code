#!/bin/bash
# Dùng: bien_dich.sh THƯ_MỤC_ĐÍCH   (cần GCC 13)
set -e; cd "$(dirname "$0")"; O=$1; D=../../code-llm/dynamic-engram-engine; C="-std=c++20 -O3 -march=icelake-server -fopenmp"
python3.11 va_nen.py $D/src "$O/va"
g++ $C -I$D/src -o "$O/dee" $D/tools/dynamic_engram_cli.cpp -ldl -lpthread & g++ $C -I"$O/va" -I. -o "$O/do_nen" do_nen.cpp -ldl -lpthread & g++ $C -I$D/src -o "$O/kernel12" kernel.cpp & wait
