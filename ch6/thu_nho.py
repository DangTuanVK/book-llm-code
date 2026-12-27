"""Ví dụ tính tay của chương 6: h = 2 nhánh, d = 4, hạng r = 2. Trộn, chèn, và khai triển nhánh thành tổng các đóng góp."""
import math
sig = lambda z: 1 / (1 + math.exp(-z)); silu = lambda z: z * sig(z)
rms = lambda v: math.sqrt(sum(a * a for a in v) / len(v)); nhan = lambda W, x: [sum(a * b for a, b in zip(h, x)) for h in W]
in_ = lambda t, v: print(f"{t:14s}", "  ".join(f"{a:8.4f}" for a in v))
h, d = 2, 4
R = [[1, -1, 1, 1], [3, 1, -1, 1]]
GAMMA = [[1, 1, 1, 1], [1, 1, 1, 1]]
A = [[1, 0, 0, 1, 0, 0, -1, 0], [0, 1, 0, 0, 1, 0, 0, 0]]                      # xuống: r x hd
C = [[2, 0], [0, 0], [0, 1], [-2, 0], [0, 2], [1, 0], [0, 0], [0, -2]]          # lên: hd x r
J = [[1, 0, 0, 0, 0, 0, 0, 1], [0, 0, 1, 0, -1, 0, 0, 0]]                       # chèn: h x hd
def tron(R):
    n = [a / rms(v) * g for v, G in zip(R, GAMMA) for a, g in zip(v, G)]
    u = nhan(A, n); z = [silu(a / h) for a in u]; g = [sig(a) for a in nhan(C, z)]
    x = [sum(g[c * d + i] * n[c * d + i] for c in range(h)) / h for i in range(d)]
    s = [a / h for a in nhan(J, n)]
    return n, u, z, g, x, s, [2 * sig(a) for a in s]
if __name__ == "__main__":
    n, u, z, g, x, s, lam = tron(R)
    in_("rms", map(rms, R)); in_("chuẩn hóa 0", n[:d]); in_("chuẩn hóa 1", n[d:]); in_("xuống u", u); in_("z = SiLU(u/h)", z)
    in_("cổng 0", g[:d]); in_("cổng 1", g[d:]); in_("x", x); in_("s", s); in_("lambda", lam)
    y = [1, 0, -1, 2]; R2 = [[a + l * b for a, b in zip(v, y)] for v, l in zip(R, lam)]
    for c in 0, 1: in_(f"nhánh {c} mới", R2[c])
    in_("cổng 1/2, x", [(a + b) / 4 for a, b in zip(n[:d], n[d:])])
