"""Tải trọng số gốc (BF16): bộ định tuyến ở tầng 3 và 23, và 512 hàng Engram ngẫu nhiên. Dùng: tai_goc.py THƯ_MỤC [LỌC]"""
import json, os, random, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
KHO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"; RA = sys.argv[1]; os.makedirs(RA, exist_ok=True)
def tai(tep, a=None, b=None): return subprocess.run(["curl", "-sSfL", "--retry", "3", "-m", "300"] + (["-r", f"{a}-{b}"] if b is not None else []) + [KHO + tep], capture_output=True, check=True).stdout
noi = json.loads(tai("model.safetensors.index.json"))["weight_map"]; dau = {}
def cho(ten):
    tep = noi[ten]
    if tep not in dau: n = struct.unpack("<Q", tai(tep, 0, 7))[0]; dau[tep] = n, json.loads(tai(tep, 8, 7 + n))
    n, h = dau[tep]; return tep, 8 + n + h[ten]["data_offsets"][0], h[ten]
if len(sys.argv) > 2: print(*[f"{t} {noi[t]} {cho(t)[2]['shape']} {cho(t)[2]['dtype']}" for t in sorted(noi) if sys.argv[2] in t][:12], sep="\n"); sys.exit()
for l in (3, 23):
    for t in ("gate.weight", "shared_expert_gate.weight"):
        ten = f"model.language_model.layers.{l}.mlp.{t}"; tep, o, x = cho(ten); c = x["data_offsets"][1] - x["data_offsets"][0]; open(f"{RA}/{l}.{t}.{x['dtype'].lower()}", "wb").write(tai(tep, o, o + c - 1)); print(ten, x["shape"], x["dtype"])
P = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"; r = random.Random(9); H = sorted(r.randrange(160003086) for _ in range(256))
def mot(h): tep, o, x = cho(f"{P}{h // 1250028}.weight"); a = o + h % 1250028 * 256; return tai(tep, a, a + 255)
for h in H: cho(f"{P}{h // 1250028}.weight")
with ThreadPoolExecutor(16) as b: d = list(b.map(mot, H))
open(RA + "/engram.bin", "wb").write(b"".join(struct.pack("<i", h) + x for h, x in zip(H, d))); print("256 hàng Engram, bảng con đầu và cuối:", H[0] // 1250028, H[-1] // 1250028)
