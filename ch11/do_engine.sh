#!/bin/bash
# Tốc độ sinh của engine với hai cách tính MoE theo số luồng, và khi đổi nút NUMA. Dùng: do_engine.sh DEE_MOE THƯ_MỤC_MÔ_HÌNH luong|numa
Q=$2; F=$(ls $Q/UD-Q4_K_M/*-00001-of*.gguf); E=$(ls $Q/engram/*.gguf_file); export OMP_PROC_BIND=close
chay() { timeout 120 taskset -c $1 "$BIN" $F --engram $E --native --threads $2 --no-igpu --temp 0 --gen $3 --prompt "Explain how the Linux page cache works, from read to writeback." 2>&1 | grep -a BEST | sed 's/.*\[\([0-9.]* tok\)/[\1/'; }
BIN=$1
if [ $3 = luong ]; then for v in 1 2; do for t in 1 2 4 8 16 24; do for k in 0 1; do g=120; [ $t -lt 8 ] && g=$((20 + 10 * t))
  echo -n "$t luồng | hai pha $k | lượt $v | "; MOE_HAI_PHA=$k OMP_PLACES="{0}:$t:2" chay 0-94:2 $t $g; done; done; done
else for v in 1 2; do for k in 0 1; do export MOE_HAI_PHA=$k
  echo -n "24 luồng nút 0 | hai pha $k | lượt $v | "; OMP_PLACES="{0}:24:2" chay 0-94:2 24 120
  echo -n "24 luồng nút 1 | hai pha $k | lượt $v | "; OMP_PLACES="{1}:24:2" chay 1-95:2 24 120
  echo -n "48 luồng hai nút | hai pha $k | lượt $v | "; OMP_PLACES="{0}:48:1" chay 0-95 48 120
  echo -n "24 luồng chia đều hai nút | hai pha $k | lượt $v | "; OMP_PLACES="{0}:24:1" chay 0-95 24 120
  echo -n "24 luồng không ghim | hai pha $k | lượt $v | "; OMP_PROC_BIND=false chay 0-95 24 120
  echo -n "48 siêu luồng nút 0 | hai pha $k | lượt $v | "; OMP_PLACES="{0}:48:2" chay 0-94:2 48 120
done; done; fi
