"""Tính lại các chỉ số của cổng G1 từ nhật ký của tác giả. Dùng: doc_nhat_ky.py THƯ_MỤC_g1_work"""
import json, math, random, sys
R = sys.argv[1] + "/"; doc = lambda p: [json.loads(l) for l in open(R + p + ".jsonl")]
def p20(r): m = r["topk"][0][1]; e = {i: math.exp(v - m) for i, v in r["topk"]}; z = sum(e.values()); return {i: v / z for i, v in e.items()}
def kl(a, b, san=1e-12): return sum(p * math.log(p / max(b.get(i, 0), san)) for i, p in a.items())
def wilson(k, n, z=1.96): p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return 100 * (c - h), 100 * (c + h)
for ten in ("en_tech", "pl_eng", "code"):
    g = doc("native_" + ten)
    for c in ("hybrid", "safe"):
        t = doc(f"cache_{c}_{ten}"); P = [(p20(a), p20(b)) for a, b in zip(g, t)]; d = [a["topk"][0][0] == b["topk"][0][0] for a, b in zip(g, t)]; k = [kl(a, b) for a, b in P]; n = len(d)
        thieu = [i for i, (a, b) in enumerate(P) if any(q > 0.01 and j not in b for j, q in a.items())]; chac = [i for i, (a, b) in enumerate(P) if max(a.values()) > 0.9]
        k6, k3 = [kl(a, b, 1e-6) for a, b in P], [kl(a, b, 1e-3) for a, b in P]
        print(f"{ten:8s}{c:7s}| top-1 {100 * sum(d) / n:.1f}% (95%: {wilson(sum(d), n)[0]:.1f}-{wilson(sum(d), n)[1]:.1f}) | KL {sum(k) / n:.3f}, trung vị {sorted(k)[n // 2]:.3f}, sàn 1e-6: {sum(k6) / n:.3f}, sàn 1e-3: {sum(k3) / n:.3f} | {len(thieu)} vị trí có token gốc > 1% nằm ngoài 20 token, chiếm {100 * sum(k[i] for i in thieu) / sum(k):.0f}% KL | vị trí gốc chắc > 90%: {len(chac)}, trùng {100 * sum(d[i] for i in chac) / len(chac):.1f}% | theo 50: " + " ".join(f"{100 * sum(d[i:i + 50]) / 50:.0f}" for i in range(0, n, 50)) + " | gốc chắc theo 50: " + " ".join(str(sum(i <= j < i + 50 for j in chac)) for i in range(0, n, 50)))
