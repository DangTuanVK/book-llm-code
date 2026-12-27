#!/bin/bash
# Dùng: lan_theo.sh THƯ_MỤC_ĐÍCH
cd "$(dirname "$0")"; g++ -std=c++20 -g -O0 -march=icelake-server -fopenmp -I../../code-llm/dynamic-engram-engine/src -o "$1/mot_hang" mot_hang.cpp
gdb -batch -x lan_theo.gdb "$1/mot_hang" 2>&1 | grep -E '^(w0|x0|ax0|p0|d0|acc0|y) ' | tee ket-qua/lan_theo.txt
