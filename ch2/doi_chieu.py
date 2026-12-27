"""So gpt_so.py với microgpt.py: sai số logit, tên sinh ra, thời gian, số đối tượng Value."""
import random, statistics as st, time
from chung2 import *
import gpt_so
ten = [l.strip() for l in open(os.path.join(mh.GOC, "input.txt")) if l.strip()]; random.seed(7); MAU = random.sample(ten, 200)
ns = mo_hinh(); moi = lambda: gpt_so.MoHinh(M["state_dict"], M["n_layer"], M["n_head"], M["block_size"])
sai = 0; n = 0; khac = 0
for t in MAU:
    tok = [BOS] + [CHU.index(c) for c in t]; K, V = [[]], [[]]; m = moi()
    for i, a in enumerate(tok[:16]):
        x, y = mh.so(ns["gpt"](a, i, K, V)), m.buoc(a, i)
        sai = max(sai, max(abs(p - q) for p, q in zip(x, y))); khac += x.index(max(x)) != y.index(max(y)); n += 1
print(f"{n} token: sai số lớn nhất của logit {sai:.2e}, số lần token đứng đầu khác nhau {khac}")
tok = [BOS] + [0] * 15
def goc():
    K, V = [[]], [[]]
    for i, a in enumerate(tok): ns["gpt"](a, i, K, V)
def so_thuong():
    m = moi()
    for i, a in enumerate(tok): m.buoc(a, i)
def bo_logit():
    m = moi()
    for i, a in enumerate(tok): m.buoc(a, i, i == 15)
def do(f, k=41):
    o = []
    for _ in range(k): a = time.perf_counter(); f(); o.append(1000 * (time.perf_counter() - a))
    q = st.quantiles(o, n=10); return st.median(o), q[0], q[-1]
R = {f.__name__: do(f) for f in (goc, so_thuong, bo_logit)}
for k, (a, b, c) in R.items(): print(f"{k:10} trung vị {a:.2f} ms cho 16 token (10%-90%: {b:.2f}-{c:.2f}), {16000 / a:.0f} token/s, gấp {R['goc'][0] / a:.1f} lần bản gốc")
dem = [0]; Va = ns["Value"]; init = Va.__init__
def dem_init(s, *a, **k): dem[0] += 1; init(s, *a, **k)
Va.__init__ = dem_init
K, V = [[]], [[]]
for i, a in enumerate(tok):
    dem[0] = 0; ns["gpt"](a, i, K, V)
    if i in (0, 15): print(f"token {i + 1}: tạo {dem[0]} đối tượng Value")
