#!/bin/bash
# Dùng: bien_dich.sh THƯ_MỤC_ĐÍCH
set -e; cd "$(dirname "$0")"; LC=${LC:-../../../../LLM/llama.cpp}
g++ -std=c++20 -O3 -march=icelake-server -fopenmp -I../../code-llm/dynamic-engram-engine/src -I$LC/ggml/include -o "$1/do_sai_so" do_sai_so.cpp -L$LC/build/bin -lggml -lggml-base -Wl,-rpath,$LC/build/bin
g++ -std=c++17 -O3 -march=native -fopenmp -o "$1/do_khoi" do_khoi.cpp
g++ -std=c++17 -O2 -I$LC/ggml/include -o "$1/nen_ggml" nen_ggml.cpp -L$LC/build/bin -lggml-base -lggml -Wl,-rpath,$LC/build/bin
g++ -std=c++20 -O2 -march=icelake-server -fopenmp -I../../code-llm/dynamic-engram-engine/src -o "$1/tich" tich.cpp
