"""Bộ nhớ liên kết 4x4 tính tay: ghi, đọc, ghi đè; rồi kiểm dạng theo khúc cho cùng kết quả với dạng hồi quy."""
import math
def doc(S, q): return [sum(a * b for a, b in zip(h, q)) for h in S]
def buoc(S, k, v, beta, lam, delta=True):
    S = [[lam * x for x in h] for h in S]; m = doc(S, k) if delta else [0.0] * len(S)
    d = [beta * (a - b) for a, b in zip(v, m)]
    return [[S[r][c] + d[r] * k[c] for c in range(len(k))] for r in range(len(S))], m, d
def in_(ten, S): print(ten); [print("   " + " ".join(f"{x:8.4f}" for x in h)) for h in S]
v_ = lambda x: "(" + "; ".join(f"{a:.4f}" for a in x) + ")"
K = [[1, 0, 0, 0], [.6, .8, 0, 0], [1, 0, 0, 0]]; V = [[2, 0, 1, -1], [0, 1, 3, 1], [-1, 2, 0, 1]]; B = [1, 1, .5]; L = [1, 1, .9]
for ten, dl in (("CỘNG DỒN (không trừ giá trị cũ)", False), ("QUY TẮC DELTA CÓ CỔNG", True)):
    print("==", ten); S = [[0.0] * 4 for _ in range(4)]
    for i, (k, v, b, l) in enumerate(zip(K, V, B, L), 1):
        S, m, d = buoc(S, k, v, b, l, dl); in_(f"bước {i}: beta={b} lambda={l}  đọc trước {v_(m)}  delta {v_(d)}", S)
        print(f"   đọc bằng k1: {v_(doc(S, K[0]))}   bằng k2: {v_(doc(S, K[1]))}")
# Dạng theo khúc, C = 3: giải hệ tam giác thay cho vòng lặp phụ thuộc S.  u_i = delta_i / (tích lambda đến i, tính từ đầu khúc)
print("== THEO KHÚC"); g = [1.0]
for l in L: g.append(g[-1] * l)
g = g[1:]; S0 = [[0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 0.5, 0], [0, 0, 0, 0.5]]
D = []            # delta_i = beta_i (v_i - g_i S0 k_i - sum_{j<i} (g_i/g_j) (k_j.k_i) delta_j)
for i in range(3):
    x = [B[i] * (V[i][r] - g[i] * doc(S0, K[i])[r] - sum(g[i] / g[j] * sum(a * b for a, b in zip(K[j], K[i])) * D[j][r] for j in range(i))) for r in range(4)]; D.append(x)
Sk = [[g[2] * S0[r][c] + sum(g[2] / g[j] * D[j][r] * K[j][c] for j in range(3)) for c in range(4)] for r in range(4)]
S = S0
for k, v, b, l in zip(K, V, B, L): S, _, d = buoc(S, k, v, b, l)
print("hệ số của hệ tam giác beta_i (g_i/g_j)(k_j.k_i):", [[round(B[i] * g[i] / g[j] * sum(a * b for a, b in zip(K[j], K[i])), 4) for j in range(i)] for i in range(3)])
print("delta:", *(v_(x) for x in D)); in_("S sau khúc", Sk); print("lệch lớn nhất so với hồi quy:", max(abs(S[r][c] - Sk[r][c]) for r in range(4) for c in range(4)))
