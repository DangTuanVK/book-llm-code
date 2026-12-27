"""Nhiệt độ, top-k, top-p trên phân phối thật sau 'emma', và tên sinh ra ở các nhiệt độ."""
import random
from chung2 import *
from chung2 import mh
ns = mo_hinh(); K, V = [[]], [[]]
for pos, t in enumerate([BOS] + [CHU.index(c) for c in "emma"]):
    lg = mh.so(ns["gpt"](t, pos, K, V))
H = lambda p: -sum(x * math.log(x) for x in p if x > 0)
thu = sorted(range(27), key=lambda i: -lg[i]); print("logit:", ", ".join(f"{TEN_TOK[i]} {lg[i]:.3f}" for i in thu[:8]))
for n in (0.25, 0.5, 1.0, 1.5, 2.0):
    p = softmax(lg, n); print(f"T = {n}: " + ", ".join(f"{TEN_TOK[i]} {p[i]:.3f}" for i in thu[:6]) + f" | entropy {H(p):.3f}, số token hiệu dụng {math.exp(H(p)):.1f}")
p = softmax(lg)
k = thu[:3]; s = sum(p[i] for i in k); print("top-k = 3:", ", ".join(f"{TEN_TOK[i]} {p[i] / s:.3f}" for i in k), f"(tổng gốc {s:.3f})")
giu, s = [], 0
for i in thu:
    giu.append(i); s += p[i]
    if s >= 0.8: break
print(f"top-p = 0,8: giữ {len(giu)} token, tổng {s:.3f}:", ", ".join(f"{TEN_TOK[i]} {p[i] / s:.3f}" for i in giu))
c = 0
print("tổng tích lũy theo mã token (cho lấy mẫu nghịch đảo), T = 1:")
for i in range(27):
    c += p[i]
    if p[i] > 0.05: print(f"   {TEN_TOK[i]} [{c - p[i]:.3f}; {c:.3f})")
co = set(l.strip() for l in open(os.path.join(mh.GOC, "input.txt")))


def sinh(nhiet, r):
    K, V = [[]], [[]]; t = BOS; o = ""
    for pos in range(M["block_size"]):
        lg = mh.so(ns["gpt"](t, pos, K, V))
        t = max(range(27), key=lambda i: lg[i]) if nhiet == 0 else r.choices(range(27), weights=softmax(lg, nhiet))[0]
        if t == BOS: break
        o += CHU[t]
    return o


print("nhiệt độ 0, hai lần:", sinh(0, None), sinh(0, None))
for n in (0.25, 0.5, 1.0, 1.5):
    r = random.Random(1); ds = [sinh(n, r) for _ in range(300)]
    print(f"T = {n}: khác nhau {len(set(ds))}/300, có trong dữ liệu {sum(x in co for x in ds)}/300, dài trung bình {sum(map(len, ds)) / 300:.1f}; ví dụ:", ", ".join(ds[:6]))
