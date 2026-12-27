"""Số đầu theo chu kỳ bán rã, từ hệ số trung bình do theo_doi ghi ra. Dùng: tom_tat.py HỆ_SỐ.bin"""
import array, math, sys
a = array.array("f"); a.frombytes(open(sys.argv[1], "rb").read()); b, r = a[:960], a[960:]
h = [math.log(.5) / math.log(x) if x > 0 else 0.0 for x in r]
for t, d, c in (("dưới 1", 0, 1), ("1 đến 8", 1, 8), ("8 đến 64", 8, 64), ("64 đến 512", 64, 512), ("512 đến 4.096", 512, 4096), ("trên 4.096", 4096, 1e99)):
    i = [k for k in range(960) if d <= h[k] < c]; print(f"{t:15s} {len(i):4d} đầu, beta trung bình {sum(b[k] for k in i) / len(i):.3f}, số tầng có ít nhất một đầu {len({k // 32 for k in i})}")
print(f"beta trung bình mọi đầu {sum(b) / 960:.3f}; rho (trung bình nhân) nhỏ nhất {min(r):.3g}")
