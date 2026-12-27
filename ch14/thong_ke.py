"""Thống kê của chương 14 trên kết quả trắc nghiệm. Dùng: thong_ke.py THƯ_MỤC_mcq (có qwen4.jsonl, gemma4.jsonl)"""
import collections, json, math, random, sys
D = sys.argv[1] + "/"; doc = lambda n: {r["id"]: r for r in map(json.loads, open(D + n + ".jsonl", encoding="utf-8"))}
q, g = doc("qwen4"), doc("gemma4"); ok = lambda r: r["pred"] == r["ans"]
def wilson(k, n, z=1.96): p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return 100 * (c - h), 100 * (c + h)
def nhi_thuc(x, y): m = x + y; return min(1, 2 * sum(math.comb(m, k) for k in range(min(x, y) + 1)) / 2 ** m) if m else 1
def so(ten, ids, okq=ok, okg=ok):
    n = len(ids); a = [okq(q[i]) for i in ids]; b = [okg(g[i]) for i in ids]; x = sum(u and not v for u, v in zip(a, b)); y = sum(v and not u for u, v in zip(a, b)); d = (y - x) / n
    cap = math.sqrt(x + y - (y - x) ** 2 / n) / n; rieng = math.sqrt(sum(p * (1 - p) / n for p in (sum(a) / n, sum(b) / n)))
    print(f"{ten:18s} n={n} | Qwen4 {100 * sum(a) / n:.1f} [{wilson(sum(a), n)[0]:.1f}; {wilson(sum(a), n)[1]:.1f}] | Gemma 4 {100 * sum(b) / n:.1f} [{wilson(sum(b), n)[0]:.1f}; {wilson(sum(b), n)[1]:.1f}] | cùng đúng {sum(u and v for u, v in zip(a, b))}, chỉ Q {x}, chỉ G {y}, cùng sai {sum(not u and not v for u, v in zip(a, b))} | hiệu {100 * d:+.1f} ± {196 * cap:.1f} (cặp), ± {196 * rieng:.1f} (coi như độc lập) | p = {nhi_thuc(x, y):.3g}")
I, B = [[i for i in q if q[i]["set"] == s] for s in ("include", "belebele")]
so("INCLUDE", I); so("Belebele", B)
kp = [i for i in q if q[i]["pred"] is None or g[i]["pred"] is None]; print("\nkhông tách được đáp án:", {n: sum(r["pred"] is None for r in d.values()) for n, d in (("Qwen4", q), ("Gemma 4", g))})
for i in kp: print("  ", i, q[i]["ans"], "| Q:", repr(q[i]["raw"])[:70], "| G:", repr(g[i]["raw"])[:70])
co = lambda r: r["pred"] is None or ok(r); print("coi mọi câu không tách được là đúng:"); so("INCLUDE", I, co, co); so("Belebele", B, co, co)
print("bỏ các câu không tách được:"); so("INCLUDE", [i for i in I if i not in kp]); so("Belebele", [i for i in B if i not in kp])
print("\nphân bố đáp án:"); [print(" ", t, dict(sorted(collections.Counter(str(r[k]) for r in d.values()).items()))) for t, d, k in (("đề", q, "ans"), ("Qwen4", q, "pred"), ("Gemma 4", g, "pred"))]
# Cỡ mẫu cần để phát hiện một chênh lệch (mức 5%, lực 80%) với tỉ lệ câu lệch pha như đã đo
print("\ncỡ mẫu cần (so sánh cặp | hai mẫu độc lập, p quanh 0,85):")
for d in (0.05, 0.03, 0.02, 0.01): e = sum(ok(q[i]) != ok(g[i]) for i in q) / len(q); print(f"  chênh {100 * d:.0f} điểm: {math.ceil((1.96 * math.sqrt(e) + 0.84 * math.sqrt(e - d * d)) ** 2 / d / d)} | {math.ceil((1.96 + 0.84) ** 2 * 2 * 0.85 * 0.15 / d / d)} mỗi mô hình")
r = random.Random(1); dd = [ok(g[i]) - ok(q[i]) for i in I]; bt = sorted(sum(r.choices(dd, k=len(dd))) / len(dd) for _ in range(4000)); print(f"\nbootstrap INCLUDE: hiệu [{100 * bt[100]:+.1f}; {100 * bt[3900]:+.1f}]")

import os
if os.path.exists(D + "questions.jsonl"):   # câu hỏi dựa trên hình không có trong đề: Atlat, biểu đồ
    de = {r["id"]: r for r in map(json.loads, open(D + "questions.jsonl", encoding="utf-8"))}; hinh = [i for i in I if any(t in de[i]["q"].lower() for t in ("atlat", "biểu đồ", "hình vẽ", "hình bên"))]
    print("\nINCLUDE theo việc cần hình và theo môn:"); so("cần hình", hinh); so("không cần hình", [i for i in I if i not in set(hinh)])
    for m, _ in collections.Counter(de[i]["subject"] for i in I).most_common(): so(m[:18], [i for i in I if de[i]["subject"] == m])
