"""Ví dụ thu nhỏ của chương 8: chọn khối trên 14 token (khối 4, ngân sách 8), phép quay vị trí, nén INT8 một vector."""
from math import cos, sin, sqrt, exp, log
def relu(x): return max(x, 0.0)
print("== Chọn khối: d = 2, hai đầu Query, khóa thô của 14 token")
K = [(2, 0), (1, 1), (0, 0), (1, -1), (0, 2), (0, 1), (-1, 2), (1, 3), (2, 1), (0, 1), (1, 2), (1, 0), (1, 1), (0, 1)]
Q = [(1.0, 0.0), (-0.6, 0.8)]; kh, ngan_sach = 4, 8; n = len(K); nk = n // kh; diem = []
for u in range(nk):
    tb = [sum(K[4 * u + j][c] for j in range(4)) / 4 for c in range(2)]; rms = sqrt(sum(x * x for x in tb) / 2); g = [x / rms for x in tb]
    tung = [sum(a * b for a, b in zip(q, g)) for q in Q]; d = sum(map(relu, tung)) / sqrt(2); diem.append(d)
    print(f"khối {u} (token {4*u}-{4*u+3}): trung bình {tb}, chuẩn hóa {[round(x, 4) for x in g]}, từng đầu {[round(x, 4) for x in tung]}, điểm {d:.4f}, điểm nếu không có ReLU {sum(tung)/sqrt(2):.4f}")
chon = sorted(sorted(range(nk), key=lambda u: -diem[u])[:ngan_sach // kh]); vt = [4 * u + j for u in chon for j in range(4)] + list(range(4 * nk, n)); print("khối được chọn", chon, "-> token", vt)
print("== Phép quay: cặp số (1; 0), tần số góc 0,5")
quay = lambda v, i, w: (v[0] * cos(i * w) - v[1] * sin(i * w), v[0] * sin(i * w) + v[1] * cos(i * w))
for a, b in ((3, 1), (10, 8), (10, 3)): q, k = quay((1, 0), a, .5), quay((1, 0), b, .5); print(f"Query ở {a}, Key ở {b}: {tuple(round(x,4) for x in q)} . {tuple(round(x,4) for x in k)} = {q[0]*k[0]+q[1]*k[1]:.4f}; cos({a-b} * 0,5) = {cos((a-b)*.5):.4f}")
print("== Bước sóng của 32 cặp trong Qwen4 (theta = 10^7, 64 chiều)")
for i in (0, 8, 16, 24, 31): w = 1e7 ** (-2 * i / 64); print(f"cặp {i}: tần số góc {w:.4g}, chu kỳ {6.283185307 / w:,.1f} token")
print("== INT8 một vector"); v = [0.80, -1.27, 0.334, 0.004]; s = max(map(abs, v)) / 127; m = [round(x / s) for x in v]; r = [s * x for x in m]; print("hệ số", s, "mã", m, "giải nén", [round(x, 4) for x in r], "sai số", [round(a - b, 4) for a, b in zip(v, r)])
e = sum((a - b) ** 2 for a, b in zip(v, r)); print("SNR", round(10 * log(sum(x * x for x in v) / e, 10), 2), "dB")
print("== Bộ nhớ mỗi token, 10 tầng"); kv = 10 * 2 * 2 * 256
for ten, b in (("INT8 + hệ số FP16", kv + 10 * 2 * 2 * 2), ("FP16", 2 * kv), ("FP32", 4 * kv), ("16 đầu KV, INT8", 8 * kv)): print(ten, b, "byte")
pool = 10 * 128 * 2 / 4; print("khóa gộp", pool, "byte")
for T in (2048, 8192, 32768, 262144, 1048576): print(T, "token: KV", round((kv + 80) * T / 1e6, 1), "MB, khóa gộp", round(pool * T / 1e6, 1), "MB; đọc mỗi token sinh ra: đầy đủ", round((kv + 80) * T / 1e6, 1), "MB, thưa", round(((kv + 80) * 2050 + pool * T) / 1e6, 1), "MB")
