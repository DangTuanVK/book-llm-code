"""Tổng hợp nhật ký "do_nen trangthai" theo cửa sổ 128 vị trí. Dùng: trang_thai.py TỆP..."""
import sys, math
R = [l.rstrip("\n").split("\t") for f in sys.argv[1:] for l in open(f, encoding="utf-8") if l.count("\t") == 11]
TEN = ["nén mọi token", "trạng thái gốc, token nén", "trạng thái nén, token gốc"]
def dong(ten, r):
    n = len(r); o = []
    for k in range(3):
        d = [float(x[3 + 3 * k]) - float(x[2]) for x in r]; tb = sum(d) / n; se = math.sqrt(sum((v - tb) ** 2 for v in d) / n / n)
        o.append(f"dCE {tb:+.3f} ± {se:.3f} KL {sum(float(x[4 + 3 * k]) for x in r) / n:.3f} top-1 {100 * sum(int(x[5 + 3 * k]) for x in r) / n:.1f}%")
    print(f"{ten:>9} n={n} | " + " | ".join(o))
print("cửa sổ | " + " | ".join(TEN))
B = 128; M = max(int(x[1]) for x in R) + 1
for b in range(0, M, B): dong(f"{b}-{min(b + B, M) - 1}", [x for x in R if b <= int(x[1]) < b + B])
dong("0-15", [x for x in R if int(x[1]) < 16]); dong("16-127", [x for x in R if 16 <= int(x[1]) < 128]); dong("mọi", R)
