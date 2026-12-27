"""Chấm các nhật ký do cong_lai.sh ghi. Dùng: cham_cong_lai.py THƯ_MỤC_g1_work THƯ_MỤC_cong_lai"""
import json, math, sys
G, O = sys.argv[1:3]; doc = lambda p: [json.loads(l) for l in open(p)]
def xs(r): m = r["topk"][0][1]; e = {i: math.exp(v - m) for i, v in r["topk"]}; z = sum(e.values()); return {i: v / z for i, v in e.items()}
def cham(ten, a, b):
    try: a, b = doc(a), doc(b)
    except FileNotFoundError: return print(ten, "| chưa có")
    n = min(len(a), len(b)); top = sum(x["topk"][0][0] == y["topk"][0][0] for x, y in zip(a, b)); sat = sorted(x["topk"][0][1] - x["topk"][1][1] for x, y in zip(a, b) if x["topk"][0][0] != y["topk"][0][0])
    P, Q = [xs(r) for r in a], [xs(r) for r in b]; kl = lambda s: sum(sum(p * math.log(p / max(y.get(i, 0), s)) for i, p in x.items()) for x, y in zip(P, Q)) / n
    lech = max(abs(dict(map(tuple, y["topk"])).get(i, v) - v) for x, y in zip(a[:n], b[:n]) for i, v in x["topk"])
    print(f"{ten:34s} | top-1 {100 * top / n:.1f}% | KL {kl(1e-12):.4f}, sàn 1e-3 {kl(1e-3):.4f} | lệch logit lớn nhất {lech:.3f} | cách biệt logit 1-2 ở chỗ lệch: {sat[len(sat) // 2] if sat else 0:.2f}")
for t in (4, 8, 24): cham(f"N100 và Xeon {t} luồng, en_tech", f"{G}/native_en_tech.jsonl", f"{O}/native_en_tech_t{t}_h256.jsonl")
for p in ("pl_eng", "code"): cham(f"N100 và Xeon 24 luồng, {p}", f"{G}/native_{p}.jsonl", f"{O}/native_{p}_t24_h256.jsonl")
cham("Xeon: 4 và 24 luồng, en_tech", f"{O}/native_en_tech_t4_h256.jsonl", f"{O}/native_en_tech_t24_h256.jsonl"); cham("Xeon: lặp lại 24 luồng", f"{O}/native_en_tech_t24_h256.jsonl", f"{O}/native_en_tech_t24_h128.jsonl")
for p in ("en_tech", "pl_eng", "code"):
    for c in ("lai", "a28"): cham(f"Xeon: native và {c}, {p}", f"{O}/native_{p}_t24_h256.jsonl", f"{O}/{c}_{p}_t24_h256.jsonl")
for c in ("lai", "a28"): cham(f"{c}: 256 và 144 chuyên gia", f"{O}/{c}_en_tech_t24_h256.jsonl", f"{O}/{c}_en_tech_t24_h144.jsonl")
