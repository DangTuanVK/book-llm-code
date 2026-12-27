"""Sức chứa: ghi n cặp ngẫu nhiên vào một ma trận 128x128, rồi đọc lại. In sai số tương đối trung bình của giá trị đọc được.
cột 1: cộng dồn, đọc mọi cặp; cột 2: delta (beta = 1), đọc mọi cặp; cột 3: delta, chỉ 16 cặp mới nhất; cột 4: như cột 3 với lambda = 0,95"""
import math, random
from multiprocessing import Pool
D, R = 128, 16        # chỉ cần 16 hàng của S: các hàng độc lập nhau
def dv(g): x = [g.gauss(0, 1) for _ in range(D)]; n = math.sqrt(sum(a * a for a in x)); return [a / n for a in x]
def chay(a):
    n, hat = a; g = random.Random(hat * 1000 + n); K = [dv(g) for _ in range(n)]; V = [[g.gauss(0, 1) for _ in range(R)] for _ in range(n)]
    def lam(delta, la):
        S = [[0.0] * D for _ in range(R)]
        for k, v in zip(K, V):
            for r in range(R):
                h = [la * x for x in S[r]]; d = v[r] - (sum(map(float.__mul__, h, k)) if delta else 0.0); S[r] = [x + d * y for x, y in zip(h, k)]
        return S
    def sai(S, chon): return sum(math.sqrt(sum((sum(map(float.__mul__, S[r], K[i])) - V[i][r]) ** 2 for r in range(R)) / sum(x * x for x in V[i])) for i in chon) / len(chon)
    moi = range(max(0, n - 16), n); c, d, q = lam(False, 1.0), lam(True, 1.0), lam(True, .95); return n, sai(c, range(n)), sai(d, range(n)), sai(d, moi), sai(q, moi)
if __name__ == "__main__":
    print(__doc__); NN = [4, 8, 16, 32, 64, 96, 128, 192, 256, 512]
    with Pool(20) as p: kq = p.map(chay, [(n, h) for n in reversed(NN) for h in range(4)], 1)
    for n in NN: r = [k[1:] for k in kq if k[0] == n]; print(f"{n:4d} " + " ".join(f"{sum(c) / len(c):.4f}" for c in zip(*r)))
