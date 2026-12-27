#!/bin/bash
# Khởi động dee khi tệp chưa có và đã có trong page cache. Dùng: do_khoi_dong.sh DEE THƯ_MỤC_MÔ_HÌNH
cd "$(dirname "$0")"; Q=$2; F=$(ls $Q/UD-Q4_K_M/*.gguf)
chay() { OMP_PROC_BIND=close OMP_PLACES="{0}:24:2" taskset -c 0-94:2 $1 $F --engram $Q/engram/*.gguf_file --native --threads 24 --no-igpu --temp 0 --gen 100 --prompt "Explain how the Linux page cache works." 2>&1 | grep -aE 'Startup|PREFILL|BEST|GEN'; }
for r in 1 2 3; do
  python3.11 -c "import os,sys;f=os.open(sys.argv[1],0);os.posix_fadvise(f,0,0,os.POSIX_FADV_DONTNEED)" $F
  echo "== lần $r, chưa có trong page cache"; chay $1
  cat $F > /dev/null; echo "== lần $r, đã có trong page cache"; chay $1
done
