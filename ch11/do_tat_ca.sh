#!/bin/bash
# Chạy lần lượt các phép đo thời gian của chương 11. Dùng: do_tat_ca.sh THƯ_MỤC_CHƯƠNG_TRÌNH THƯ_MỤC_MÔ_HÌNH TỆP_MOE LLAMA_SERVER TỆP_DO_TSV
cd "$(dirname "$0")"; B=$1; Q=$2; F=$(ls $Q/UD-Q4_K_M/*-00001-of*.gguf); export OMP_PROC_BIND=close; K=ket-qua
for t in 1 2 4 8 16 24; do OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 $B/rao $t; done > $K/rao.txt
for t in 2 4 8 16 24; do OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 $B/rao $t; done > $K/rao_ngu.txt
for t in 1 2 4 8 16 24; do OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 $B/moe_song $F $3 $t; done > $K/moe_song.txt
OMP_PLACES="{0}:24:2" taskset -c 0-94:2 $B/moe_song $F $3 24 ram >> $K/moe_song.txt
unset OMP_PROC_BIND; bash do_engine.sh $B/dee_moe $Q numa > $K/engine_numa.txt
bash do_prefill_lo.sh $4 $Q > $K/prefill_lo.txt
OMP_PROC_BIND=close OMP_PLACES="{0}:24:2" taskset -c 0-94:2 $B/nhieu_luot $F $Q/engram/*.gguf_file $5 24 > $K/nhieu_luot.txt
