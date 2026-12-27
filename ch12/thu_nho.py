"""Ví dụ tính tay của chương 12: Hadamard bậc 4, làm trơn, lượng tử hóa 4 mức, tra bảng; và bước tối ưu cho phân phối chuẩn."""
import math
H = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
r = [1, -1, 1, 1]
def xoay(v): u = [a * b for a, b in zip(v, r)]; return [sum(h * a for h, a in zip(H[i], u)) / 2 for i in range(4)]
def luong(w, muc):
    """nửa bước tối ưu cho phân phối chuẩn, sau đó khớp bước theo bình phương tối thiểu"""
    d = 2 * {4: 0.4979, 8: 0.2930}[muc] * math.sqrt(sum(a * a for a in w) / len(w)); q = [2 * min(max(math.floor(a / d) + muc // 2, 0), muc - 1) - (muc - 1) for a in w]
    al = sum(a * b for a, b in zip(w, q)) / sum(b * b for b in q); return q, al, [al * b for b in q]
dot = lambda a, b: sum(x * y for x, y in zip(a, b)); f = lambda v: "(" + "; ".join(f"{a:.3f}" for a in v) + ")"
w, x = [-0.2, 0.9, -0.1, 0.2], [0.4, -0.4, 2.0, 0.3]
print("w", w, "x", x, "w.x =", round(dot(w, x), 4))
def thu(ten, w1, x1):
    q, al, wh = luong(w1, 4); e = dot(wh, x1) - dot(w, x); print(f"{ten:28s} w' {f(w1)} x' {f(x1)} | q {q} alpha {al:.4f} w^ {f(wh)} SNR {10 * math.log10(dot(w1, w1) / sum((a - b) ** 2 for a, b in zip(w1, wh))):.1f} | tích {dot(wh, x1):+.4f} | lệch {e:+.4f}"); return q, al
thu("thẳng", w, x); q, al = thu("xoay", xoay(w), xoay(x))
s = [round(math.sqrt(abs(b) / abs(a)), 1) for a, b in zip(w, x)]; print("s = căn(|x|/|w|):", f(s)); w2, x2 = [a * b for a, b in zip(w, s)], [a / b for a, b in zip(x, s)]
thu("làm trơn", w2, x2); q, al = thu("làm trơn và xoay", xoay(w2), xoay(x2))
J = lambda s: sum((a * b) ** 2 for a, b in zip(w, s)) * sum((a / b) ** 2 for a, b in zip(x, s)); print("J(1) =", round(J([1] * 4), 4), " J(s) =", round(J(s), 4), " (tổng |w x|)^2 =", round(sum(abs(a * b) for a, b in zip(w, x)) ** 2, 4))
# tra bảng: x' lượng tử hóa tới 31, mã c = (q + 3) / 2
xs = xoay(x2); m = max(map(abs, xs)); xq = [round(a / m * 31) for a in xs]; c = [(a + 3) // 2 for a in q]; lo = sum((b & 1) << i for i, b in enumerate(c)); hi = sum((b >> 1) << i for i, b in enumerate(c)); T = [sum(xq[i] for i in range(4) if k >> i & 1) + 128 for k in range(16)]
print("xq", xq, "bước x", round(m / 31, 5), "mã c", c, "lo", lo, "hi", hi, "T[lo]", T[lo], "T[hi]", T[hi], "bảng", T); tong = 2 * (2 * T[hi] + T[lo]) - (2 * 3 * 128 + 3 * sum(xq)); print("tổng q.xq =", tong, dot(q, xq), "| kết quả", round(tong * al * m / 31, 4))
# bước tối ưu
phi = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi); Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
def mse(d, M):
    t = 0
    for k in range(M // 2):
        a, b, v = 2 * k * d, (2 * k + 2) * d if k < M // 2 - 1 else 40, (2 * k + 1) * d
        t += 2 * ((1 + v * v) * (Phi(b) - Phi(a)) + a * phi(a) - b * phi(b) - 2 * v * (phi(a) - phi(b)))
    return t
for M in (4, 8, 16, 32, 64):
    l, h = 0.001, 1.0
    for _ in range(200):
        a, b = l + (h - l) / 3, h - (h - l) / 3
        if mse(a, M) < mse(b, M): h = b
        else: l = a
    e = mse(l, M); print(f"{M:2d} mức: nửa bước {l:.4f} sigma, sai số {e:.5f}, SNR {-10 * math.log10(e):.2f} dB")
