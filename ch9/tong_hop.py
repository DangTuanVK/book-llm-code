"""Gộp hai ngôn ngữ của theo_doi: mức tăng cross-entropy và sai số chuẩn. Dùng: tong_hop.py THƯ_MỤC"""
import math, os, struct, sys
B = sys.argv[1]; doc = lambda t: struct.unpack(f"<{os.path.getsize(t) // 8}d", open(t, "rb").read()); tb = lambda x: sum(x) / len(x)
def se(x): m = tb(x); return math.sqrt(sum((v - m) ** 2 for v in x) / len(x) / len(x))
print("# kiểu | CE | tăng ± sai số | tăng ở Anh | tăng ở Việt")
for nhom, ks in (("moe", "goc tuyen_fp32 k6 k4 k2 k1 deu hang_9_16 tinh ngau_nhien khong_chung chi_chung"), ("eng", "goc eng_hang_khac eng_chi_2 eng_chi_3 eng_tat eng_khong_chap eng_alpha_tb eng_alpha_1")):
    g = {l: doc(f"{B}/{nhom}_{l}.ce.goc") for l in ("en", "vi")}
    for k in ks.split():
        if not all(os.path.exists(f"{B}/{nhom}_{l}.ce.{k}") for l in g): print(k, "chưa có"); continue
        x = {l: doc(f"{B}/{nhom}_{l}.ce.{k}") for l in g}; d = {l: [a - b for a, b in zip(x[l], g[l])] for l in g}; t = d["en"] + d["vi"]; assert len(t) == 2040
        print(f"{k} {tb(x['en'] + x['vi']):.4f} {tb(t):.4f} {se(t):.4f} {tb(d['en']):.4f} {tb(d['vi']):.4f}")
