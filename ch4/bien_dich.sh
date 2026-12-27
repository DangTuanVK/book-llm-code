#!/bin/bash
# Biên dịch hai chương trình đối chứng: ma_dee (tokenizer gốc của dee) và ma_lc (tokenizer của llama.cpp).
set -e; cd "$(dirname "$0")"; DEE=../../code-llm/dynamic-engram-engine; LC=${LC:-../../../../LLM/llama.cpp}
RA=${1:?thư mục đích}; mkdir -p "$RA"
g++ -std=c++20 -O3 -I$DEE/src -o "$RA/ma_dee" ma_dee.cpp
g++ -std=c++17 -O2 -I$LC/include -I$LC/ggml/include -o "$RA/ma_lc" ma_lc.cpp -L$LC/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LC/build/bin
