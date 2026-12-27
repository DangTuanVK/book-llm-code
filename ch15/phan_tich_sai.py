"""Chia câu hỏi theo kết quả truy hồi của engine và đếm phần tiếng của câu hỏi có trong đoạn đúng.
Dùng: phan_tich_sai.py doan.txt hoi.tsv ENGINE.tsv BM25.tsv   (hai tệp sau do truy_hoi và bm25.py ghi: cột đầu là đoạn đúng, cột hai là đoạn được chọn)"""
import re, sys
tach = lambda s: set(re.findall(r"\w+", s.lower())); doc = lambda p: [l.rstrip("\n").split("\t") for l in open(p, encoding="utf-8")]
D = [l.rstrip("\n") for l in open(sys.argv[1], encoding="utf-8")]; Q, E, B = map(doc, sys.argv[2:5]); assert len(Q) == len(E) == len(B)
nhom = {"đúng đoạn": [], "sai đoạn": [], "không có kết quả": []}
for q, e, b in zip(Q, E, B):
    t = tach(q[1]); k = "không có kết quả" if len(e) < 2 or e[1] in ("", "-1") else "đúng đoạn" if e[1] == q[0] else "sai đoạn"
    nhom[k].append((len(t & tach(D[int(q[0])])) / len(t), b[1:2] == q[:1]))
for k, v in nhom.items(): print(f"{k}: {len(v)} câu | tiếng của câu hỏi có trong đoạn đúng {100 * sum(x for x, _ in v) / len(v):.1f}% | BM25 chọn đúng {sum(y for _, y in v)} câu")
