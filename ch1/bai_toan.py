"""Số liệu cho mục Bài toán có lời giải."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ba_token import SD, TU, nap, so

def dau1(q, K, V, ns):
    s = [sum(a * b for a, b in zip(q, k)) / 2 ** .5 for k in K]
    w = so(ns["softmax"]([ns["Value"](x) for x in s]))
    return s, w, [sum(a * v[j] for a, v in zip(w, V)) for j in (0, 1)]

ns = nap(); K = [(1, 1), (0, 0), (1, -1)]; V = [(1, -1), (2, 0), (1, 1)]; r = lambda t: [round(x, 4) for x in t]
print("Bài 1, q = (2, 1):", *map(r, dau1((2, 1), K, V, ns)))
print("Bài 1, q = (4, 2):", *map(r, dau1((4, 2), K, V, ns)))
print("Bài 1, q = (0, 0):", *map(r, dau1((0, 0), K, V, ns)))
V_, d, T, L, H = 27, 16, 16, 1, 4
ma = {"wte": V_ * d, "wpe": T * d, "attention": 4 * d * d * L, "MLP": 8 * d * d * L, "lm_head": V_ * d}
print("Bài 2:", ma, "tổng", sum(ma.values()), "; attention chiếm", round(100 * ma["attention"] / sum(ma.values()), 1), "%")
print("Bài 3: KV cache", 2 * L * T * d, "số;", "attention đọc cả tên 16 vị trí:", sum(4 * d * d + 2 * t * d for t in range(1, T + 1)), "phép nhân; tính lại từ đầu ở mỗi bước:", sum(sum(4 * d * d + 2 * u * d for u in range(1, t + 1)) for t in range(1, T + 1)))
