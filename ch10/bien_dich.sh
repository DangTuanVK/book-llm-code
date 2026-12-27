#!/bin/bash
# Dùng: bien_dich.sh THƯ_MỤC_ĐÍCH [CHƯƠNG_TRÌNH...]   (LC: thư mục llama.cpp đã build)
set -e; cd "$(dirname "$0")"; O=$1; shift; [ $# -gt 0 ] || set -- do_lenh thang kernel dung do_q6k; LC=${LC:-../../../../LLM/llama.cpp}
for t in "$@"; do g++ -std=c++20 -O3 -march=icelake-server -fopenmp -I../../code-llm/dynamic-engram-engine/src -I$LC/ggml/include -o "$O/$t" $t.cpp -L$LC/build/bin -lggml -lggml-cpu -lggml-base -Wl,-rpath,"$(realpath $LC/build/bin)" & done; wait
# Hai chương trình chạy cả mô hình, dùng bản sao tệp đầu có điểm móc (va_kernel.py)
D=../../code-llm/dynamic-engram-engine; python3.11 va_kernel.py $D/src "$O/va"
g++ -std=c++20 -O3 -march=icelake-server -fopenmp -I"$O/va" -o "$O/ce" ce.cpp -ldl -lpthread &
g++ -std=c++20 -O3 -march=icelake-server -fopenmp -I"$O/va" -o "$O/dee_kernel" $D/tools/dynamic_engram_cli.cpp -ldl -lpthread & wait
