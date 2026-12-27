#!/bin/bash
# Dùng: lan_theo.sh DEE_TRACE THƯ_MỤC_MÔ_HÌNH   (DEE_TRACE: xem code/ch3/bien_dich.sh, DEE_OPT="-O1 -fno-inline")
cd "$(dirname "$0")"; Q=$2
gdb -batch -x lan_theo.gdb --args $1 $Q/UD-Q4_K_M/*-00001-of-00002.gguf --engram $Q/engram/*.gguf_file --native --threads ${NT:-24} --no-igpu --temp 0 --gen 1 --prompt "Hi" 2>&1 | grep -aE '^(gửi|chờ|trộn|tầng|lớp|#)' | sed -E 's/^(#[0-9]+).* at ([^ ]+)$/\1 \2/' | grep -v libgomp > ket-qua/lan_theo.txt
