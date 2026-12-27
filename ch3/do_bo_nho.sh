#!/bin/bash
# Bộ nhớ thường trú của dee --native theo số token đã xử lý. Dùng: do_bo_nho.sh DEE THƯ_MỤC_MÔ_HÌNH
cd "$(dirname "$0")"; Q=$2
for g in 1 10 30 100 300 600; do
  OMP_PROC_BIND=close OMP_PLACES="{0}:24:2" taskset -c 0-94:2 $1 $Q/UD-Q4_K_M/*-00001-of-00002.gguf --engram $Q/engram/*.gguf_file --native --threads 24 --no-igpu --temp 0.7 --gen $g \
    --prompt "Explain how the Linux page cache works, from read to writeback." 2>&1 | grep -aoE 'Startup.*Threads|ctx [0-9]+/.*MiB' | tr '\n' ' '; echo "gen $g"
done > ket-qua/bo_nho.txt
