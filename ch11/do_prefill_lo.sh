#!/bin/bash
# Tốc độ đọc prompt của llama.cpp theo số token xử lý cùng lúc (-ub), 24 luồng, nút 0. Dùng: do_prefill_lo.sh LLAMA_SERVER THƯ_MỤC_MÔ_HÌNH
cd "$(dirname "$0")"; Q=$2; T=$(mktemp -d); python3 ../ch3/prompt_dai.py 1250 > $T/p.txt
for ub in 1 2 4 8 16 32 64 128 256 512; do
  OMP_PROC_BIND=close taskset -c 0-94:2 $1 -m $Q/UD-Q4_K_M/*-00001-of-00002.gguf --ple $Q/engram/*.gguf_file --host 127.0.0.1 --port 18442 -t 24 -tb 24 -np 1 -c 4096 -b 512 -ub $ub > $T/s.log 2>&1 & P=$!
  for i in $(seq 90); do curl -sf 127.0.0.1:18442/health > /dev/null && break; kill -0 $P || { tail -3 $T/s.log; exit 1; }; sleep 1; done
  python3 - $T/p.txt $ub <<'X'
import json, sys, urllib.request
def goi(p, n): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18442/completion", json.dumps(dict(prompt=p, n_predict=n, temperature=0, ignore_eos=True, cache_prompt=False)).encode(), {"Content-Type": "application/json"})))["timings"]
p = open(sys.argv[1]).read(); ub = int(sys.argv[2]); goi(p[:200], 2); t = sorted((goi(p, 1) for _ in range(1 if ub < 4 else 3)), key=lambda t: t["prompt_ms"]); t = t[len(t) // 2]
print(f"ub {ub:3d} | {t['prompt_n']} token | {t['prompt_ms']:.0f} ms | {t['prompt_per_second']:.1f} token/s", flush=True)
X
  kill $P; wait $P 2>/dev/null
done; rm -r $T
