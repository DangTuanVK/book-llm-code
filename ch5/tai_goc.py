"""Tải từng lát trọng số gốc (BF16) của Qwen4-35B-A3B bằng HTTP Range, không tải cả mô hình. Dùng: tai_goc.py THƯ_MỤC"""
import concurrent.futures as cf, json, os, struct, subprocess, sys
KHO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"; RA = sys.argv[1]; os.makedirs(RA, exist_ok=True)
def tai(tep, a=None, b=None):
    lenh = ["curl", "-sSfL", "--retry", "3", "-m", "300"] + (["-r", f"{a}-{b}"] if b is not None else []) + [KHO + tep]
    return subprocess.run(lenh, capture_output=True, check=True).stdout
noi = json.loads(tai("model.safetensors.index.json"))["weight_map"]
P = "model.language_model.layers."
# tên lát, tensor gốc, số phần tử đầu của chiều thứ nhất cần lấy
CAN = [(f"L{l}.{k}", f"{P}{l}.mlp.experts.{k}_proj", 16) for l in (0, 16, 36) for k in ("gate_up", "down")]
CAN += [("L3.q", P + "3.self_attn.q_proj.weight", None), ("L3.o", P + "3.self_attn.o_proj.weight", None), ("L0.out", P + "0.linear_attn.out_proj.weight", None), ("lm_head", "lm_head.weight", 16384)]
dau = {}
def doc_dau(tep):
    n = struct.unpack("<Q", tai(tep, 0, 7))[0]
    return tep, n, json.loads(tai(tep, 8, 7 + n))
with cf.ThreadPoolExecutor(6) as p:
    for tep, n, h in p.map(doc_dau, sorted({noi[t] for _, t, _ in CAN})): dau[tep] = n, h
    def mot(c):
        ten, t, so = c; n, h = dau[noi[t]]; x = h[t]; a, b = x["data_offsets"]; sh = list(x["shape"])
        assert x["dtype"] == "BF16", x
        if so: b = a + (b - a) // sh[0] * so; sh[0] = so
        d = tai(noi[t], 8 + n + a, 8 + n + b - 1); assert len(d) == b - a
        open(f"{RA}/{ten}.bf16", "wb").write(d)
        return ten, t, x["shape"], sh, len(d)
    kq = list(p.map(mot, CAN))
json.dump({k[0]: k[1:4] for k in kq}, open(f"{RA}/muc_luc.json", "w"), indent=1)
for k in kq: print(*k)
