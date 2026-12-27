#!/bin/bash
# Chạy lại cổng G1 của tác giả trên máy thử nghiệm: ép đúng chuỗi token của tác giả qua --native và hai cache nén, đồng thời đo tốc độ.
# Dùng: cong_lai.sh DEE MÔ_HÌNH ENGRAM THƯ_MỤC_CACHE G1_WORK THƯ_MỤC_RA   (chạy lần lượt, máy rảnh)
D=$1 M=$2 E=$3 K=$4 G=$5 O=$6; mkdir -p $O
chay() { # cấu hình, prompt, số luồng, số chuyên gia giữ trong bộ nhớ
  local n=$1_$2_t$3_h$4 a=(--cache $K/$1.n100cache); [ $1 = native ] && a=(--native)
  OMP_NUM_THREADS=$3 OMP_PROC_BIND=close OMP_PLACES="{0}:$3:2" taskset -c 0-94:2 $D $M --engram $E "${a[@]}" --prompt-file $G/prompt_$2.txt --replay-tokens $G/replay_$2.txt --temp 0 --threads $3 --hot-experts $4 --dump-logits-jsonl $O/$n.jsonl --dump-logits-topn 20 --no-mtp --no-suffix --ue-inject-chunks 0 --no-sysprompt-cache --no-igpu --no-batch-prefill > $O/$n.log 2>&1
  echo "$n | $(grep 'forced steps' $O/$n.log | sed 's/.*steps in //')"; }
for t in 4 8 24; do for c in native lai a28; do chay $c en_tech $t 256; done; done
for p in pl_eng code; do for c in native lai a28; do chay $c $p 24 256; done; done
for c in lai a28; do chay $c en_tech 24 144; done
chay native en_tech 24 128   # lặp lại --native để xem kết quả có lặp lại từng bit
