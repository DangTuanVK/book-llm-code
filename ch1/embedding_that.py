"""Độ giống nhau giữa các embedding token đã học (cosine), tính từ trong_so.json."""
import json, math, os
m = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chung", "trong_so.json")))
E = dict(zip(m["uchars"] + ["BOS"], m["state_dict"]["wte"]))
cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
na = "aeiou"; pa = [c for c in m["uchars"] if c not in na]
for c in "aeiouyn":
    gan = sorted((x for x in E if x != c), key=lambda x: -cos(E[c], E[x]))
    print(c, "gần nhất:", ", ".join(f"{x} {cos(E[c], E[x]):.3f}" for x in gan[:4]), "| xa nhất:", f"{gan[-1]} {cos(E[c], E[gan[-1]]):.3f}")
tb = lambda A, B: (lambda v: sum(v) / len(v))([cos(E[a], E[b]) for a in A for b in B if a < b or A != B])
print(f"cosine trung bình: nguyên âm với nguyên âm {tb(na, na):.3f}; phụ âm với phụ âm {tb(pa, pa):.3f}; nguyên âm với phụ âm {tb(na, pa):.3f}")
print("ma trận a e i o u:")
for a in na:
    print(a, " ".join(f"{cos(E[a], E[b]):6.3f}" for b in na))
