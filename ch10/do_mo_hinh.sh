#!/bin/bash
# Tốc độ và cross-entropy của cả engine khi thay kernel. Dùng: do_mo_hinh.sh THƯ_MỤC_CHƯƠNG_TRÌNH THƯ_MỤC_MÔ_HÌNH VĂN_BẢN
cd "$(dirname "$0")"; B=$1; Q=$2; F=$(ls $Q/UD-Q4_K_M/*-00001-of-00002.gguf); E=$(ls $Q/engram/*.gguf_file); export OMP_PROC_BIND=close
for v in 1 2; do for t in 4 8 24; do for k in 0 q4,q5 q4,q5,q6; do g=120; [ $t = 4 ] && g=60
  echo -n "$t luồng | $k | lượt $v | "; KERNEL_MOI=$k OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 $B/dee_kernel $F --engram $E --native --threads $t --no-igpu --temp 0 --gen $g --prompt "Explain how the Linux page cache works, from read to writeback." 2>&1 | grep -a BEST
done; done; done > ket-qua/toc_do_mo_hinh.txt
for k in 0 bf16; do echo "## $k"; KERNEL_MOI=$k OMP_PLACES="{0}:24:2" taskset -c 0-94:2 $B/theo_doi8 $F $E gio 2>/dev/null | grep -m5 -E 'thưa +(512|2020|2100|4096|8192) token'; done > ket-qua/qsa_bf16.txt
for s in 0:en 1:vi; do OMP_PLACES="{${s%:*}}:24:2" taskset -c ${s%:*}-95:2 $B/ce $F $E $3 ${s#*:} 0 3 4 7 15 > ket-qua/ce_${s#*:}.txt 2>/dev/null & done; wait
# Đối chứng: 16 = kernel gốc cộng nhiễu cỡ sai số làm tròn, 32 = so trực tiếp kernel gốc và kernel mới trên vector x thật (chỉ văn bản tiếng Anh)
OMP_PLACES="{0}:24:2" taskset -c 0-95:2 $B/ce $F $E $3 en 0 16 32 0 > ket-qua/ce_doi_chung.txt 2>/dev/null
