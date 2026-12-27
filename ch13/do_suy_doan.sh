#!/bin/bash
# Tốc độ sinh khi có và không có token nháp, chạy lần lượt trên máy rảnh.
# Dùng: do_suy_doan.sh DEE MÔ_HÌNH ENGRAM CACHE_A2_8L THƯ_MỤC_NHẬT_KÝ [SỐ_LUỒNG]
cd "$(dirname "$0")"; D=$1 M=$2 E=$3 K=$4 O=$5 T=${6:-4}; mkdir -p $O; export OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES="{0}:$T:2"
chay() { # nhãn yêu cầu, tên cấu hình, tham số...
  local y=$1 n=$2; shift 2; local p; p=$(printf '%b' "$(grep "^$y	" yeu_cau.tsv | cut -f2)")
  taskset -c 0-94:2 $D $M --engram $E "$@" --prompt "$p" --no-think --temp 0 --threads $T --hot-experts 256 --gen 200 --ue-inject-chunks 0 --no-sysprompt-cache --no-igpu --no-batch-prefill < /dev/null > $O/${y}_$n.txt 2> $O/${y}_$n.err
  echo "$y | $n | $(grep 'tok/s' $O/${y}_$n.txt | tail -1 | cut -c1-330) | $(sed -n '/OUTPUT START/,/OUTPUT END/p' $O/${y}_$n.txt | grep -v 'tok/s\|OUTPUT' | md5sum | cut -c1-8)"; }
for y in hoi_dap_vi ma_moi sua_ma json; do
  chay $y khong --cache $K --no-mtp --no-suffix
  chay $y engine --cache $K --mtp
  chay $y engine_du_chuyen_gia --cache $K --mtp --moe-spec-budget 0
done
chay ma_moi native_khong --native --no-mtp --no-suffix; chay ma_moi native_engine --native --mtp
