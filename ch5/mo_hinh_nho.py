"""Lượng tử hóa trọng số của microgpt.py xuống b bit, đo cross-entropy trên 600 tên và tỉ lệ đoán giống bản gốc."""
import json, math, multiprocessing as mp, os, random, sys
D = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path[:0] = [os.path.join(D, "..", "chung"), os.path.join(D, "..", "ch2")]
import microgpt_ham as mh; from gpt_so import MoHinh, softmax
m = json.load(open(os.path.join(D, "..", "chung", "trong_so.json"))); ten = [l.strip() for l in open(os.path.join(mh.GOC, "input.txt")) if l.strip()]
random.seed(7); MAU = random.sample(ten, 600)
def nen(h, b):
    n = 2 ** (b - 1) - 1; a = max(map(abs, h))
    return [a / n * math.floor(v / a * n + 0.5) for v in h] if a else h
def chay(b):
    sd = {k: [nen(h, b) if b else h for h in w] for k, w in m["state_dict"].items()}
    s = sum(v * v for w in m["state_dict"].values() for h in w for v in h); e = sum((u - v) ** 2 for k, w in m["state_dict"].items() for h, g in zip(w, sd[k]) for u, v in zip(h, g))
    M = MoHinh(sd, m["n_layer"], m["n_head"], 16); ds, dd = [], []
    for t in MAU:
        tok = [26] + [m["uchars"].index(c) for c in t] + [26]; tok = tok[:17]
        for i in range(len(tok) - 1): p = softmax(M.buoc(tok[i], i)); ds.append(-math.log(p[tok[i + 1]])); dd.append(max(range(27), key=p.__getitem__))
    return b, 10 * math.log10(s / e) if e else math.inf, sum(ds) / len(ds), dd
if __name__ == "__main__":
    with mp.Pool(8) as p: kq = p.map(chay, [0, 8, 6, 5, 4, 3, 2])
    for b, r, l, dd in kq: print(f"{b or 'gốc':>4} bit: SNR {r:6.2f} dB, cross-entropy {l:.4f} (tăng {l - kq[0][2]:+.4f}), token đứng đầu giống bản gốc {100 * sum(a == c for a, c in zip(dd, kq[0][3])) / len(dd):.1f}%")
