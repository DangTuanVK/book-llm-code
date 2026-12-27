"""Tải trọng số gốc (BF16) của Gated DeltaNet ở tầng 0 và 16, trừ ma trận chiếu ra. Dùng: tai_goc.py THƯ_MỤC"""
import json, os, struct, subprocess, sys
KHO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"; RA = sys.argv[1]; os.makedirs(RA, exist_ok=True)
def tai(tep, a=None, b=None): return subprocess.run(["curl", "-sSfL", "--retry", "3", "-m", "300"] + (["-r", f"{a}-{b}"] if b is not None else []) + [KHO + tep], capture_output=True, check=True).stdout
noi = json.loads(tai("model.safetensors.index.json"))["weight_map"]; dau = {}
for l in (0, 16):
    for t in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "conv1d.weight", "norm.weight", "A_log", "dt_bias"):
        ten = f"model.language_model.layers.{l}.linear_attn.{t}"; tep = noi[ten]
        if tep not in dau: n = struct.unpack("<Q", tai(tep, 0, 7))[0]; dau[tep] = n, json.loads(tai(tep, 8, 7 + n))
        n, h = dau[tep]; x = h[ten]; a, b = x["data_offsets"]; d = tai(tep, 8 + n + a, 8 + n + b - 1); assert len(d) == b - a
        open(f"{RA}/{l}.{t.removesuffix('.weight')}.{x['dtype'].lower()}", "wb").write(d); print(l, t, x["shape"], x["dtype"], flush=True)
