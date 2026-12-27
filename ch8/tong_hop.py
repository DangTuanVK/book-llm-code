"""Trung bình bốn văn bản từ ket-qua/dai.txt. Sai số chuẩn: căn tổng bình phương chia 4. Dùng: tong_hop.py > ket-qua/tong_hop.txt"""
import re
from math import sqrt
D = {}; T = {}; K = []; tr = []; C = []
for l in open("ket-qua/dai.txt", encoding="utf8"):
    if m := re.match(r"(\S+)\s+\S+ chép (\S+) \((\S+) ± (\S+)\) mới (\S+) \((\S+) ± (\S+)\)", l): D.setdefault(m[1], []).append([float(x) for x in m.groups()[1:]])
    elif l.startswith("tang"): a = l.replace("|", " ").split(); T.setdefault(int(a[1]), []).append([float(x) for x in a[2:]])
    elif l.startswith("khoảng cách"): K.append([float(x) for x in l.split(":")[1].split()] if ":" in l else 0)
    elif l.startswith("trung"): tr.append([float(x) for x in l.split()[1:]])
    elif l.startswith("cổng"): C.append(float(l.split()[3]))
tb = lambda v: sum(v) / len(v)
print("# kiểu | chép lại: CE, thay đổi, sai số | văn bản mới: CE, thay đổi, sai số")
for k, r in D.items(): print(k, *(f"{x:.4f}" for x in (tb([a[0] for a in r]), tb([a[1] for a in r]), sqrt(sum(a[2] ** 2 for a in r)) / len(r), tb([a[3] for a in r]), tb([a[4] for a in r]), sqrt(sum(a[5] ** 2 for a in r)) / len(r))))
print("# tầng | chọn | gần nhất | tốt nhất | tỉ lệ token | token 0 | đoạn A | tỉ lệ token nguồn được chọn")
for i, (t, r) in enumerate(T.items()): print("tang", t, *(f"{tb([a[j] for a in r]):.4f}" for j in range(6)), f"{tb([a[i] for a in tr]):.4f}")
print("tb", *(f"{tb([tb([a[j] for a in r]) for r in T.values()]):.4f}" for j in range(6)), f"{tb([tb(a) for a in tr]):.4f}"); print("khoang", *(f"{tb([a[j] for a in K]):.4f}" for j in range(7))); print("cong", tb(C), len(C))
