"""Tách logit thành phần của embedding, attention, MLP; và xem nơ-ron MLP phản ứng với token nào."""
import random
from chung2 import *
from gpt_so import rmsnorm, nhan
sd = M["state_dict"]; ns = mo_hinh(); n = M["n_embd"]
ghi = []; lin = ns["linear"]
def linear(x, w): r = lin(x, w); ghi.append((mh.so(x), mh.so(r))); return r
ns["linear"] = linear
def phan(t, i, K, V):
    """Trả về ba phần của logit (embedding, attention, MLP), nơ-ron sau ReLU, logit gốc."""
    ghi.clear(); g = mh.so(ns["gpt"](t, i, K, V))
    x0 = rmsnorm([a + b for a, b in zip(sd["wte"][t], sd["wpe"][i])])
    return [nhan(sd["lm_head"], p) for p in (x0, ghi[3][1], ghi[5][1])], ghi[5][0], g
K, V = [[]], [[]]
for i, t in enumerate([BOS] + [CHU.index(c) for c in "emma"]): P, m, g = phan(t, i, K, V)
print("sau 'emma', logit = embedding + attention + MLP")
for v in sorted(range(27), key=lambda v: -g[v])[:5] + sorted(range(27), key=lambda v: g[v])[:2]:
    print(f"   {TEN_TOK[v]:4} {P[0][v]:+.3f} {P[1][v]:+.3f} {P[2][v]:+.3f} = {sum(p[v] for p in P):+.3f} (gpt: {g[v]:+.3f})")
print(f"số nơ-ron khác 0: {sum(a > 0 for a in m)}/64; nơ-ron đóng góp nhiều nhất cho 'n':")
W2, U = sd["mlp"] if "mlp" in sd else sd["layer0.mlp_fc2"], sd["lm_head"]
dg = lambda j, v: m[j] * sum(U[v][r] * W2[r][j] for r in range(n))
v = CHU.index("n")
for j in sorted(range(64), key=lambda j: -abs(dg(j, v)))[:4]: print(f"   nơ-ron {j}: giá trị {m[j]:.3f}, đóng góp {dg(j, v):+.3f}")
ten = [l.strip() for l in open(os.path.join(mh.GOC, "input.txt")) if l.strip()]; random.seed(7); MAU = random.sample(ten, 600)
tong = [0] * 3; N = 0; hd = [[0] * 27 for _ in range(64)]; dc = [0] * 27; so_hd = []
for s in MAU:
    K, V = [[]], [[]]
    for i, t in enumerate(([BOS] + [CHU.index(c) for c in s])[:16]):
        P, m, g = phan(t, i, K, V); N += 1; dc[t] += 1; so_hd.append(sum(a > 0 for a in m))
        for a, p in enumerate(P):
            tb = sum(p) / 27; tong[a] += math.sqrt(sum((x - tb) ** 2 for x in p) / 27)
        for j in range(64): hd[j][t] += m[j] > 0
print(f"{N} token; độ lệch chuẩn của phần logit, trung bình: embedding {tong[0]/N:.3f}, attention {tong[1]/N:.3f}, MLP {tong[2]/N:.3f}")
print(f"số nơ-ron khác 0 mỗi token: trung bình {sum(so_hd)/N:.2f}, ít nhất {min(so_hd)}, nhiều nhất {max(so_hd)}")
chet = sum(sum(h) == 0 for h in hd); print("nơ-ron luôn bằng 0:", chet)
print("nơ-ron, tỉ lệ token làm nơ-ron khác 0, các token vào có tỉ lệ khác 0 >= 0,5 (token xuất hiện >= 20 lần)")
for j in sorted(range(64), key=lambda j: -sum(hd[j])): 
    if sum(hd[j]): print(f"   {j:2d} {sum(hd[j]) / N:.3f} ", " ".join(f"{TEN_TOK[t] if t != BOS else 'BOS'}:{hd[j][t] / dc[t]:.2f}" for t in sorted(range(27), key=lambda t: -hd[j][t] / max(dc[t], 1)) if dc[t] >= 20 and hd[j][t] / dc[t] >= .5))
