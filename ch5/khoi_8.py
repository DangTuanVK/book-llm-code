"""Khối 8 phần tử tính tay: lượng tử đối xứng và bất đối xứng 4 bit, tích vô hướng, và công thức sai số trên số Gauss."""
import math, random
w = [0.31, -0.12, 0.05, 0.42, -0.26, 0.18, -0.04, 0.22]; x = [1, -2, 0.5, 1, 2, -1, 3, 0.5]
lam = lambda v: math.floor(v + 0.5)
def do(ten, q, wh):
    e = [a - b for a, b in zip(w, wh)]; s = sum(a * a for a in w) / sum(a * a for a in e)
    print(f"{ten}: q = {q}\n   ŵ = {[round(a, 4) for a in wh]}\n   e = {[round(a, 4) for a in e]}\n   |e|max = {max(map(abs, e)):.4f}, SNR = {s:.1f} = {10 * math.log10(s):.2f} dB, w.x = {sum(a * b for a, b in zip(w, x)):.4f}, ŵ.x = {sum(a * b for a, b in zip(wh, x)):.4f}")
D = max(map(abs, w)) / 7; q = [lam(a / D) for a in w]; print("Δ đối xứng", D); do("đối xứng, q trong [-7; 7]", q, [D * a for a in q])
m = min(w); D = (max(w) - m) / 15; q = [lam((a - m) / D) for a in w]; print("Δ bất đối xứng", D, "min", m); do("bất đối xứng, q trong [0; 15]", q, [D * a + m for a in q])
best = max(((lambda q, w: (sum(a * b for a, b in zip(q, w)) ** 2 / sum(a * a for a in q), D, sum(a * b for a, b in zip(q, w)) / sum(a * a for a in q), q))([max(-8, min(7, lam(a / D))) for a in w], w) for D in [0.42 / 7 * (0.7 + 0.005 * i) for i in range(140)]), key=lambda t: t[0])
print("tìm tỉ lệ tốt nhất: Δ khởi đầu", round(best[1], 4), "Δ tối ưu", round(best[2], 5)); do("đối xứng, tỉ lệ tối ưu", best[3], [best[2] * a for a in best[3]])
random.seed(1)
print("\nSố Gauss, khối B phần tử: E[max^2]/sigma^2, SNR dự đoán 10log10(12 n^2/E[max^2]) và đo, n = 127 và 7")
for B in (8, 16, 32, 64, 256, 2048):
    N = 200000 // B; M = 0; s = 0; e = [0, 0]
    for _ in range(N):
        g = [random.gauss(0, 1) for _ in range(B)]; a = max(map(abs, g)); M += a * a / N; s += sum(v * v for v in g)
        for i, n in enumerate((127, 7)): D = a / n; e[i] += sum((v - D * lam(v / D)) ** 2 for v in g)
    print(f"B = {B:5}: {M:6.2f}  8 bit {10 * math.log10(12 * 127 ** 2 / M):6.2f} {10 * math.log10(s / e[0]):6.2f}   4 bit {10 * math.log10(12 * 49 / M):6.2f} {10 * math.log10(s / e[1]):6.2f}")
