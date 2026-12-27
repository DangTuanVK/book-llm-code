#!/bin/bash
# Tốc độ kernel khi ma trận nằm trong bộ nhớ chính, theo số luồng. Dùng: do_kernel.sh KERNEL > ket-qua/kernel_ram.txt   (mỗi lúc chỉ chạy một phép đo thời gian)
for v in 1 2; do for t in 1 4 8 16 24; do echo "## $t luồng, lượt $v"; OMP_PROC_BIND=close OMP_PLACES="{0}:$t:2" taskset -c 0-94:2 $1 $t $((t < 4 ? 400 : 1600)) 2>/dev/null; done; done
