"""Thiết kế tay một đầu attention luôn đọc token ngay trước, chạy bằng linear và softmax của microgpt.py."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chung"))
from microgpt_ham import nap, so

T = 4; ns = nap(); V = ns["Value"]; lin, sm = ns["linear"], ns["softmax"]
mt = lambda M: [[V(x) for x in h] for h in M]
for c in (1, 2, 3, 4):
    WK = mt([[c * (r == p) for p in range(T)] for r in range(T)])        # k_t = c * (vector đơn vị thứ t)
    WQ = mt([[c * (p == r + 1) for p in range(T)] for r in range(T)])    # q_i = c * (vector đơn vị thứ i-1)
    K = []
    print(f"c = {c}, điểm ở token ngay trước = {c * c / T ** .5:g}")
    for i in range(T):
        p = [V(float(j == i)) for j in range(T)]
        K.append(lin(p, WK)); q = lin(p, WQ)
        s = [sum(a * b for a, b in zip(q, k)) / T ** 0.5 for k in K]
        print("   vị trí", i, "trọng số", [round(x, 3) for x in so(sm(s))])
