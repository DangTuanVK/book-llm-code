"""Ví dụ tính tay của chương 14: KL, perplexity, khoảng Wilson, xác suất qua cổng, McNemar."""
import math
kl = lambda p, q: sum(a * math.log(a / b) for a, b in zip(p, q))
print("KL thí dụ 1", round(kl((.6, .3, .1), (.5, .4, .1)), 4), "chiều ngược", round(kl((.5, .4, .1), (.6, .3, .1)), 4), "| gần hòa", round(kl((.5, .49, .01), (.49, .5, .01)), 5))
P = (.6, .3, .1, .6); Q = (.5, .4, .1, .5); ce = lambda v: -sum(map(math.log, v)) / len(v); print("CE", round(ce(P), 4), round(ce(Q), 4), "ppl", round(math.exp(ce(P)), 3), round(math.exp(ce(Q)), 3), "tỉ số", round(math.exp(ce(Q) - ce(P)), 3))
def wilson(k, n, z=1.96): p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return round(100 * (c - h), 1), round(100 * (c + h), 1)
for k, n in ((125, 200), (131, 200), (190, 200), (950, 1000), (9, 10), (10, 10)): p = k / n; h = 1.96 * math.sqrt(p * (1 - p) / n); print(k, n, "Wilson", wilson(k, n), "xấp xỉ chuẩn", (round(100 * (p - h), 1), round(100 * (p + h), 1)))
qua = lambda p, n, m: sum(math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log(1 - p)) for k in range(m, n + 1))
print("xác suất đạt >= 95% trong n vị trí:"); [print("  tỉ lệ thật", p, {n: round(qua(p, n, math.ceil(.95 * n)), 3) for n in (200, 1000, 5000)}, "cả ba prompt 200:", round(qua(p, 200, 190) ** 3, 3)) for p in (.93, .94, .95, .96, .97, .98)]
print("McNemar 29/80:", 2 * sum(math.comb(109, k) for k in range(30)) / 2 ** 109, "| 32/39:", round(2 * sum(math.comb(71, k) for k in range(33)) / 2 ** 71, 3), "| 2/8:", round(2 * sum(math.comb(10, k) for k in range(3)) / 2 ** 10, 4))
