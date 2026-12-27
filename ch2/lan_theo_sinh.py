"""Theo dõi vòng lặp sinh: token vào, độ dài cache, số ngẫu nhiên, token được chọn. Lấy mẫu nghịch đảo viết tay, T = 0,5."""
import random
from chung2 import *
from chung2 import mh
ns = mo_hinh(); r = random.Random(3); K, V = [[]], [[]]; t = BOS; o = ""
for pos in range(M["block_size"]):
    vao = "BOS" if t == BOS else CHU[t]
    p = softmax(mh.so(ns["gpt"](t, pos, K, V)), 0.5); u = r.random(); c = 0
    for i, x in enumerate(p):
        c += x
        if u < c: break
    top = sorted(range(27), key=lambda j: -p[j])[:3]
    print(f"{pos} vào {vao:3} cache {len(K[0])} | " + ", ".join(f"{TEN_TOK[j]} {p[j]:.3f}" for j in top) + f" | u = {u:.3f} rơi vào [{c - p[i]:.3f}; {c:.3f}) -> {TEN_TOK[i]}")
    t = i
    if t == BOS: break
    o += CHU[t]
print("tên:", o)
