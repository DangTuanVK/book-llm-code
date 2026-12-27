"""Tải trọng số gốc (BF16) của sáu lần trộn bằng HTTP Range. Dùng: tai_goc.py THƯ_MỤC"""
import json, os, struct, subprocess, sys
KHO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"; RA = sys.argv[1]; os.makedirs(RA, exist_ok=True)
def tai(tep, a=None, b=None):
    return subprocess.run(["curl", "-sSfL", "--retry", "3", "-m", "300"] + (["-r", f"{a}-{b}"] if b is not None else []) + [KHO + tep], capture_output=True, check=True).stdout
noi = json.loads(tai("model.safetensors.index.json"))["weight_map"]; dau = {}; P = "model.language_model."
KHOI = {80: P + "hyper_connection_mixer."} | {k: P + f"layers.{k // 2}.{'mlp' if k % 2 else 'attn'}_hyper_connection." for k in (0, 1, 39, 40, 79)}
for k, p in KHOI.items():
    for t in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
        ten = p + t + ".weight"
        if ten not in noi: print(k, t, "không có trong kho"); continue
        tep = noi[ten]
        if tep not in dau: n = struct.unpack("<Q", tai(tep, 0, 7))[0]; dau[tep] = n, json.loads(tai(tep, 8, 7 + n))
        n, h = dau[tep]; x = h[ten]; a, b = x["data_offsets"]; d = tai(tep, 8 + n + a, 8 + n + b - 1); assert len(d) == b - a and x["dtype"] == "BF16"
        open(f"{RA}/{k}.{t}.bf16", "wb").write(d); print(k, t, x["shape"], len(d))
