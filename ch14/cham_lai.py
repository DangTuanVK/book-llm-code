"""Kiểm công cụ chấm của engine trên các nhật ký logit: vị trí bị loại khi tính perplexity, và cận của KL.
Dùng: cham_lai.py THƯ_MỤC_g1_work [THƯ_MỤC_q]   (thư mục thứ hai chứa q_*.jsonl: engine --native chạy lại trên máy thử nghiệm)"""
import json, math, random, sys
R = sys.argv[1] + "/"; doc = lambda p: [json.loads(l) for l in open(p)]
def xs(r): m = r["topk"][0][1]; e = {i: math.exp(v - m) for i, v in r["topk"]}; z = sum(e.values()); return {i: v / z for i, v in e.items()}
def cham(ten, a, b):
    n = min(len(a), len(b)); a, b = a[:n], b[:n]; P, Q = [xs(r) for r in a], [xs(r) for r in b]; t = [r["next_id"] for r in a]
    lp, lq = [math.log(p[i]) if i in p else None for p, i in zip(P, t)], [math.log(p[i]) if i in p else None for p, i in zip(Q, t)]
    co = [i for i in range(n) if lp[i] is not None and lq[i] is not None]; mat = [i for i in range(n) if lp[i] is not None and lq[i] is None]
    r = math.exp(sum(lp[i] - lq[i] for i in co) / len(co)); san = [min(b[i]["topk"][-1][1] - b[i]["topk"][0][1], 0) for i in mat]
    r2 = math.exp((sum(lp[i] - lq[i] for i in co) + sum(lp[i] - s for i, s in zip(mat, san))) / (len(co) + len(mat)))
    top = sum(x["topk"][0][0] == y["topk"][0][0] for x, y in zip(a, b)); sat = [x["topk"][0][1] - x["topk"][1][1] for x, y in zip(a, b) if x["topk"][0][0] != y["topk"][0][0]]
    kl = sum(sum(p * math.log(p / max(y.get(i, 0), 1e-12)) for i, p in x.items()) for x, y in zip(P, Q)) / n
    print(f"{ten:16s} | n={n} | top-1 {100 * top / n:.1f}% | KL {kl:.4f} | tỉ số ppl của công cụ {r:.3f} trên {len(co)} vị trí; loại {len(mat)} vị trí; cận dưới khi tính cả các vị trí này {r2:.3f} | cách biệt logit 1-2 của bản gốc ở chỗ lệch: trung vị {sorted(sat)[len(sat) // 2] if sat else 0:.2f}")
for t in ("en_tech", "pl_eng", "code"):
    g = doc(R + f"native_{t}.jsonl")
    if len(sys.argv) > 2: cham("chạy lại/" + t, g, doc(sys.argv[2] + f"/q_{t}.jsonl"))
    for c in ("hybrid", "safe"): cham(f"{c}/{t}", g, doc(R + f"cache_{c}_{t}.jsonl"))
# KL trên 20 token đầu so với KL đầy đủ, dữ liệu tổng hợp
r = random.Random(3); print("\ntổng hợp, từ điển 5.000 token: nhiễu | KL đầy đủ | KL 20 token đầu, sàn 1e-12 | KL 20 token đầu, sàn 1e-3")
for sd in (0.2, 0.5, 1.0, 2.0):
    S = [0, 0, 0]
    for _ in range(60):
        l = [r.gauss(0, 2.2) for _ in range(5000)]; m = [x + r.gauss(0, sd) for x in l]; lz = lambda v: (lambda M: M + math.log(sum(math.exp(x - M) for x in v)))(max(v)); a, b = lz(l), lz(m)
        S[0] += sum(math.exp(x - a) * (x - a - y + b) for x, y in zip(l, m)) / 60; f = lambda v: xs({"topk": sorted(enumerate(v), key=lambda t: -t[1])[:20]}); p, q = f(l), f(m)
        for j, s in ((1, 1e-12), (2, 1e-3)): S[j] += sum(x * math.log(x / max(q.get(i, 0), s)) for i, x in p.items()) / 60
    print(f"  {sd} | {S[0]:.4f} | {S[1]:.4f} | {S[2]:.4f}")
