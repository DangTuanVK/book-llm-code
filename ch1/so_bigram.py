"""Trên cùng 600 tên của tat_dau.py: cross-entropy của bigram có và không có vị trí; độ lớn đầu ra attention."""
import collections, json, math, os, sys
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
from tat_dau import MAU, ten, mh, m
c, cv = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
for t in ten:
    for i, (a, b) in enumerate(zip("." + t, t + ".")):
        c[a][b] += 1; cv[a, i][b] += 1
cap = [(a, i, b) for t in MAU for i, (a, b) in enumerate(list(zip("." + t, t + "."))[:16])]
L = lambda f: -sum(math.log(f(*x)) for x in cap) / len(cap)
print(f"{len(cap)} token; bigram {L(lambda a, i, b: c[a][b] / sum(c[a].values())):.4f}; bigram theo vị trí {L(lambda a, i, b: cv[a, i][b] / sum(cv[a, i].values())):.4f} (đếm trên toàn tập, gồm cả mẫu)")
ns = mh.nap(m["state_dict"], m["n_layer"], m["n_embd"], m["n_head"]); goc = ns["linear"]; so = mh.so; ghi = []
W = ns["state_dict"]["layer0.attn_wo"]; F1 = ns["state_dict"]["layer0.mlp_fc1"]
rms = lambda v: math.sqrt(sum(x * x for x in v) / len(v))
ns["linear"] = lambda x, w: (lambda y: (ghi.append(rms(so(y))) if w is W else None, y)[1])(goc(x, w))
for t in MAU[:100]:
    K, V = [[]], [[]]
    for pos, k in enumerate([26] + [m["uchars"].index(x) for x in t]):
        if pos < 16: ns["gpt"](k, pos, K, V)
print(f"độ lớn (căn trung bình bình phương) của đầu ra attention: trung bình {sum(ghi) / len(ghi):.3f}; của phần dư: 1,000")
