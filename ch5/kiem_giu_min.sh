#!/bin/bash
# q4k.py với giá trị nhỏ nhất giữ nguyên trong vòng thử, so với ggml. Dùng: kiem_giu_min.sh GỐC.bf16 KHỐI_GGML
cd "$(dirname "$0")"; T=$(mktemp -d); sed 's/tot, lo = (e, d, m), m/tot = (e, d, m)/' q4k.py > $T/q.py; python3.11 $T/q.py "$@"; rm -r $T
