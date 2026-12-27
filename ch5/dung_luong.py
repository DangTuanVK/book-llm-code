"""Số tham số và số byte theo kiểu dữ liệu trong tệp GGUF; phần chuyên gia đọc cho mỗi token. Dùng: dung_luong.py TỆP.gguf"""
import math, os, re, sys
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ch4"))
from bpe import doc_gguf
K = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 30: ("BF16", 1, 2), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 23: ("IQ4_XS", 256, 136)}
t = {}; cg = {}; hang = 0
for ten, c, k, _ in doc_gguf(sys.argv[1])[1]:
    n = math.prod(c); b = n // K[k][1] * K[k][2]; u = t.setdefault(k, [0, 0]); u[0] += n; u[1] += b
    m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps", ten)
    if m and int(m[1]) < 40: u = cg.setdefault(k, [0, 0]); u[0] += n; u[1] += b
for nhan, d in (("cả tệp", t), ("chuyên gia, tầng 0-39", cg)):
    N, B = (sum(v[i] for v in d.values()) for i in (0, 1)); print(f"{nhan}: {N / 1e9:.3f} tỉ tham số, {B / 1e9:.3f} GB, {8 * B / N:.3f} bit mỗi tham số")
    for k, (n, b) in sorted(d.items(), key=lambda v: -v[1][1]): print(f"  {K[k][0]:7} {n / 1e6:10.1f} triệu ({100 * n / N:5.1f}%) {b / 1e6:10.1f} MB ({100 * b / B:5.1f}%)")
    if d is cg: print(f"  mỗi token đọc 8/256: {B / 32e6:.0f} MB"); [print(f"    nếu tất cả là {K[k][0]}: {N / K[k][1] * K[k][2] / 32e6:.0f} MB") for k in (30, 8, 14, 13, 12, 23)]
