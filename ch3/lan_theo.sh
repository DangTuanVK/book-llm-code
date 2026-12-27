#!/bin/bash
# Dùng: lan_theo.sh DEE THƯ_MỤC_MÔ_HÌNH > ket-qua/lan_theo.txt
Q=$2; cd "$(dirname "$0")"
taskset -c 0-94:2 gdb -batch -x lan_theo.gdb --args $1 $Q/UD-Q4_K_M/*-00001-of-00002.gguf --engram $Q/engram/*.gguf_file --native --threads 1 --no-igpu --temp 0 --gen 4 --prompt "Hi" 2>&1
