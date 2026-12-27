"""Mô hình ngôn ngữ bằng phép đếm: xác suất ký tự kế tiếp trên tập tên của microgpt.py."""
import collections, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chung"))
from microgpt_ham import GOC

ten = [d.strip() for d in open(os.path.join(GOC, "input.txt")) if d.strip()]
dem = collections.defaultdict(collections.Counter)
for t in ten:
    for a, b in zip("." + t, t + "."):  # dấu chấm đánh dấu biên của tên
        dem[a][b] += 1
print(f"{len(ten)} tên, {len(set(''.join(ten)))} chữ cái, {sum(sum(c.values()) for c in dem.values())} cặp")
for a in ".qe":
    tong = sum(dem[a].values())
    print(f"sau {a!r} ({tong} lần):", ", ".join(f"{b} {n} = {n / tong:.4f}" for b, n in dem[a].most_common(5)))
p = 1.0
for a, b in zip(".emma", "emma."):
    x = dem[a][b] / sum(dem[a].values())
    p *= x
    print(f"P({b}|{a}) = {dem[a][b]}/{sum(dem[a].values())} = {x:.4f}")
print(f"P(emma) = {p:.3e}, -ln trung bình mỗi ký tự = {-math.log(p) / 5:.4f}")
tb = -sum(n * math.log(n / sum(c.values())) for c in dem.values() for n in c.values()) / sum(sum(c.values()) for c in dem.values())
print(f"-ln trung bình trên toàn tập: bigram {tb:.4f}; đoán đều 27 ký tự {math.log(27):.4f}")
for n in range(1, 6):
    ng = {("." * n + t + ".")[i:i + n] for t in ten for i in range(len(t) + 1)}
    print(f"ngữ cảnh {n} ký tự: {len(ng)} ngữ cảnh đã gặp trên {27 ** n} có thể")
