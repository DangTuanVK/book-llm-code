"""Ví dụ tính tay của chương 13: lấy mẫu suy đoán, số token kỳ vọng, hệ số tăng tốc, tra hậu tố."""
import random
p, q = (0.5, 0.3, 0.2), (0.7, 0.2, 0.1); a = sum(map(min, p, q)); r = [max(0, x - y) for x, y in zip(p, q)]; R = [x / sum(r) for x in r]
print("chấp nhận", round(a, 4), "phần dư", [round(x, 4) for x in R], "tổng hợp", [round(min(x, y) + (1 - a) * z, 4) for x, y, z in zip(p, q, R)])
g = random.Random(1); n = 200000; dem = [0] * 3
for _ in range(n):
    d = g.choices(range(3), q)[0]; dem[d if g.random() < min(1, p[d] / q[d]) else g.choices(range(3), R)[0]] += 1
print("mô phỏng", n, "lượt:", [round(x / n, 4) for x in dem])
print("chỉ nhận khi trùng token lấy mẫu độc lập:", round(sum(x * y for x, y in zip(p, q)), 4))
E = lambda a, K: (1 - a ** (K + 1)) / (1 - a)
for a in (0.5, 0.7, 0.8, 0.9): print("alpha", a, [round(E(a, K), 2) for K in range(1, 9)])
# t(B) = 1 + (B - 1) c: chi phí một lượt B token so với một token; d: chi phí một token nháp
for c, d in ((0.1, 0.03), (0.35, 0.03), (0.8, 0.03)):
    for a in (0.5, 0.8, 0.9): S = [E(a, K) / (1 + K * (c + d)) for K in range(1, 9)]; print(f"c={c} d={d} alpha={a}:", [round(x, 2) for x in S], "K tốt nhất", S.index(max(S)) + 1)
def tra(h, duoi, m, K):  # khớp hậu tố dài nhất, ưu tiên gần nhất
    tot, vt = 0, -1
    for i in range(len(h) - 2, m - 2, -1):
        k = 0
        while k < min(len(duoi), i + 1) and h[i - k] == duoi[-1 - k]: k += 1
        if k >= m and k > tot: tot, vt = k, i
    return tot, h[vt + 1:vt + 1 + K] if vt >= 0 else []
h = "a b c d e x b c d f y b c d".split(); print("tra hậu tố:", tra(h, h, 3, 3), "| thêm x trước:", tra("a b c d e x b c d f a b c d".split(), "a b c d".split(), 3, 3))
