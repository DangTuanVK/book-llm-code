"""BM25 trên cùng kho để đối chiếu. Đơn vị: tiếng (âm tiết), hoặc tiếng kèm cặp tiếng liền nhau. Dùng: bm25.py doan.txt hoi.tsv RA.tsv"""
import collections, math, re, sys
def tach(s, cap): t = re.findall(r"\w+", s.lower()); return t + ([a + "_" + b for a, b in zip(t, t[1:])] if cap else [])
D = [l.rstrip("\n") for l in open(sys.argv[1], encoding="utf-8")]; Q = [l.rstrip("\n").split("\t") for l in open(sys.argv[2], encoding="utf-8")]
for cap in (0, 1):
    T = [collections.Counter(tach(d, cap)) for d in D]; L = [sum(t.values()) for t in T]; tb = sum(L) / len(L); chi = collections.defaultdict(list)
    for i, t in enumerate(T):
        for w, n in t.items(): chi[w].append((i, n))
    ra, h1, h3, rr = [], 0, 0, 0
    for q in Q:
        s = collections.Counter()
        for w in set(tach(q[1], cap)):
            idf = math.log(1 + (len(D) - len(chi.get(w, ())) + .5) / (len(chi.get(w, ())) + .5))
            for i, n in chi.get(w, ()): s[i] += idf * n * 2.2 / (n + 1.2 * (.25 + .75 * L[i] / tb))
        x = [i for i, _ in s.most_common()]; g = int(q[0]); k = x.index(g) + 1 if g in x else 0; h1 += k == 1; h3 += 1 <= k <= 3; rr += 1 / k if k else 0; ra.append(x[:3])
    print(f"BM25 {'tiếng + cặp tiếng' if cap else 'tiếng'} | đúng đoạn đầu {h1} ({100 * h1 / len(Q):.1f}%) | trong ba đoạn đầu {h3} ({100 * h3 / len(Q):.1f}%) | MRR {rr / len(Q):.3f}")
open(sys.argv[3], "w").write("".join(f"{q[0]}\t" + "\t".join(map(str, x)) + "\n" for q, x in zip(Q, ra)))
