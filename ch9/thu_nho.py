"""Các ví dụ tính tay của chương: MoE bốn chuyên gia, băm n-gram với bảng nhỏ, sàng 1 bit bốn chiều, đếm tham số và byte."""
import math
softmax = lambda z: [math.exp(v - max(z)) / sum(math.exp(u - max(z)) for u in z) for v in z]; sig = lambda z: 1 / (1 + math.exp(-z)); silu = lambda z: z * sig(z)
print("== MoE: 4 chuyên gia, chọn 2"); x = [1.0, 2.0]; R = [[1, 0], [0, 1], [-1, 0], [1, 0.25]]; z = [sum(a * b for a, b in zip(r, x)) for r in R]; p = softmax(z); t = sorted(range(4), key=lambda e: -p[e])[:2]; w = [p[e] / sum(p[i] for i in t) for e in t]
print("logit", z, "softmax", [round(v, 4) for v in p], "chọn", t, "khối lượng", round(sum(p[e] for e in t), 4), "trọng số", [round(v, 4) for v in w])
G = {1: ([1, 0], [0, 1], [1, 1]), 3: ([0, 1], [1, 0], [2, -1])}; y = [0, 0]
for e, v in zip(t, w):
    g, u, d = G[e]; a = sum(i * j for i, j in zip(g, x)); b = sum(i * j for i, j in zip(u, x)); h = silu(a) * b; o = [h * c for c in d]; y = [i + v * j for i, j in zip(y, o)]; print(f"chuyên gia {e}: g.x = {a}, u.x = {b}, SiLU = {silu(a):.4f}, h = {h:.4f}, đầu ra {[round(c, 4) for c in o]}")
print("tổng", [round(c, 4) for c in y])
print("== Băm: a = (3, 5, 7), hai bảng 11 và 13 hàng cho cặp, 17 và 19 cho bộ ba"); a = (3, 5, 7)
for t0, t1, t2 in ((9, 4, 6), (9, 4, 2), (4, 9, 6)): h2 = t0 * a[0] ^ t1 * a[1]; h3 = h2 ^ t2 * a[2]; print(f"t = ({t0}, {t1}, {t2}): tích {t0 * a[0]}, {t1 * a[1]}, {t2 * a[2]}; h2 = {h2}, h3 = {h3}; hàng {h2 % 11}, {h2 % 13}, {h3 % 17}, {h3 % 19}")
print("== Cổng Engram"); 
for s in (-4, -1, 0, 1, 4, 16): print(s, round(sig(math.copysign(math.sqrt(abs(s)), s)), 4), round(sig(s), 4))
print("== Sàng 1 bit, 5 hàng 4 chiều"); X = [1.0, 0.5, -0.5, 0.25]; W = [[0.9, 0.3, -0.4, 0.2], [0.5, 0.5, 0.5, 0.5], [-0.8, 0.2, 0.6, -0.4], [0.2, 0.3, -1.1, 0.4], [1.0, -0.2, -0.2, -0.2]]
for r in W: al = sum(map(abs, r)) / 4; b = [1 if v >= 0 else -1 for v in r]; print(r, "alpha", round(al, 4), "dấu", b, "điểm", round(al * sum(i * j for i, j in zip(b, X)), 4), "logit", round(sum(i * j for i, j in zip(r, X)), 4))
print("== Đếm"); cg = 3 * 512 * 2048; print("một chuyên gia", cg, "| một tầng 257:", 257 * cg, "| 40 tầng", 40 * 257 * cg, "| mỗi token 40 x 9:", 40 * 9 * cg, "| bộ định tuyến 40 x 256 x 2048:", 40 * 257 * 2048)
eng = 160003086 * 128; ple = 2048 * 8192 + 2048 * 2048 + 3 * 8192 + 4 * 8192; print("Engram", eng, "| đọc mỗi token", 16 * 128, "tham số,", 16 * 136, "byte | phần trộn", ple); print("đầu ra", 248320 * 2048, "| Q8_0", 248320 * 2048 // 32 * 34 / 1e6, "MB | 1 bit", 248320 * 272 / 1e6, "MB | kiểm lại 1.024 hàng", 1024 * 2176 / 1e6, "MB")
print("va chạm sinh nhật: số cụm để kỳ vọng một lần cùng va chạm cả 8 bảng: n^2 / 2 / (1e7)^8 = 1 ->", f"{math.sqrt(2 * 1e56):.2e}")
