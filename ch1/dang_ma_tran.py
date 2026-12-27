"""Attention đầu 1 của ví dụ ba token viết dạng ma trận, có và không có mặt nạ nhân quả."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ba_token import chay

Q = [(0, 1), (2, 0), (2, 1)]; K = [(1, 1), (0, 0), (1, -1)]; V = [(1, -1), (2, 0), (1, 1)]
S = [[sum(a * b for a, b in zip(q, k)) / math.sqrt(2) for k in K] for q in Q]


def sm(s):
    e = [0.0 if x == -math.inf else math.exp(x - max(s)) for x in s]
    return [x / sum(e) for x in e]


in_ra = lambda ten, M: print(ten, *["  " + "  ".join(f"{x:7.3f}" for x in h) for h in M], sep="\n")
in_ra("S:", S)
che = [[x if t <= i else -math.inf for t, x in enumerate(h)] for i, h in enumerate(S)]
for ten, M in (("có mặt nạ", che), ("không mặt nạ", S)):
    A = [sm(h) for h in M]; R = [[sum(a * v[j] for a, v in zip(h, V)) for j in (0, 1)] for h in A]
    in_ra(f"A {ten}:", A); in_ra(f"R {ten}:", R)
    print("  sai khác lớn nhất với cách tính từng token:", f"{max(abs(R[i][j] - chay(in_ra=False)[i][j]) for i in range(3) for j in (0, 1)):.1e}")
