"""Đếm phép nhân từng khối, đo thời gian sinh có và không có KV cache."""
import statistics as st, time
from chung2 import *
ns = mo_hinh(); Va = ns["Value"]; goc = Va.__mul__; dem = [0]; W = {id(w): k for k, w in ns["state_dict"].items()}
def nhan(a, b):
    dem[0] += isinstance(b, Va); return goc(a, b)
Va.__mul__ = nhan; lin = ns["linear"]; tk = {}
def linear(x, w):
    a = dem[0]; r = lin(x, w); tk[W[id(w)]] = tk.get(W[id(w)], 0) + dem[0] - a; return r
ns["linear"] = linear
K, V = [[]], [[]]
for pos in range(16):
    dem[0] = 0; tk.clear(); ns["gpt"](0, pos, K, V)
    if pos in (0, 15): print("T =", pos + 1, "tổng", dem[0], tk, "phần khác", dem[0] - sum(tk.values()))
ns = mo_hinh(); g = ns["gpt"]; tok = [BOS] + [0] * 15
def co():
    K, V = [[]], [[]]; o = []
    for pos in range(16):
        a = time.perf_counter(); g(tok[pos], pos, K, V); o.append(time.perf_counter() - a)
    return o
def khong():
    o = []
    for n in range(1, 17):
        a = time.perf_counter(); K, V = [[]], [[]]
        for pos in range(n): r = g(tok[pos], pos, K, V)
        o.append(time.perf_counter() - a)
    return o
A = [co() for _ in range(15)]; B = [khong() for _ in range(15)]
md = lambda X, i: 1000 * st.median(x[i] for x in X)
for i in (0, 3, 7, 15): print(f"token {i + 1:2d}: có cache {md(A, i):.2f} ms, tính lại {md(B, i):.2f} ms")
print(f"cả chuỗi 16 token: có {1000 * st.median(map(sum, A)):.1f} ms, tính lại {1000 * st.median(map(sum, B)):.1f} ms, gấp {st.median(map(sum, B)) / st.median(map(sum, A)):.1f}")
