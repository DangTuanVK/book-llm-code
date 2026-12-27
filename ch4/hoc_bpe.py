"""Học quy tắc ghép BPE mức byte từ các đoạn văn tiếng Việt, rồi đo số token mỗi từ theo số quy tắc."""
import collections, sys
from bpe import BYTE, tach
from ngu_lieu import doan
_, vi, _ = doan(); hoc, thu = vi[:400], vi[400:]
def dem(d):
    c = collections.Counter(m for s in d for m in tach(s))
    return [[[BYTE[b] for b in m.encode()], n] for m, n in c.items()]
A, B = dem(hoc), dem(thu)
def ap(ds, cap):
    moi = cap[0] + cap[1]
    for x, _ in ds:
        i = 0
        while i < len(x) - 1:
            if (x[i], x[i + 1]) == cap: x[i:i + 2] = [moi]
            i += 1
tu = lambda d: sum(len(s.split()) for s in d)
NG = {c: b for b, c in BYTE.items()}
hien = lambda t: bytes(NG[c] for c in t).decode("utf-8", "backslashreplace").replace(" ", "_")
M = int(sys.argv[1]); print("đoạn học", len(hoc), "đoạn thử", len(thu), "mảnh khác nhau", len(A))
for r in range(M + 1):
    if r in (0, 10, 30, 100, 300, 1000, 2000) or r == M:
        print(f"{r:5} quy tắc: học {sum(len(x) * n for x, n in A) / tu(hoc):.3f} token/từ, thử {sum(len(x) * n for x, n in B) / tu(thu):.3f}")
    cap = collections.Counter()
    for x, n in A:
        for p in zip(x, x[1:]): cap[p] += n
    p, n = max(cap.items(), key=lambda kv: (kv[1], kv[0]))
    if r < 24: print(f"      hạng {r:2}: {hien(p[0])!r} + {hien(p[1])!r} -> {hien(p[0] + p[1])!r}  ({n} lần)")
    ap(A, p); ap(B, p)
