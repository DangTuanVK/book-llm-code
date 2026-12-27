"""Thống kê từ tệp .moe và .eng do theo_doi ghi. Dùng: thong_ke.py EN VI  (hai tiền tố)"""
import math, os, struct, sys
from array import array
T = 40; tb = lambda x: sum(x) / len(x)
def doc(tt):
    d = open(tt + ".moe", "rb").read(); n = len(d) // 3200; return [[struct.unpack_from("<8h12f8h", d, 3200 * i + 80 * l) for l in range(T)] for i in range(n)]
A, B = doc(sys.argv[1]), doc(sys.argv[2]); X = A + B; n = len(X); print(f"{len(A)} token Anh, {len(B)} token Việt; mỗi token {8 * T} lượt chọn")
print("# tầng | khối lượng softmax của 8 | trọng số lớn nhất, nhỏ nhất | cổng dùng chung | rms dùng chung, rms định tuyến | chuyên gia khác nhau đã dùng | số hiệu dụng exp(H) | phần của 26 chuyên gia (10%) hay dùng nhất | trùng với token trước (trong 8) | cosin tần suất Anh-Việt | trùng cả 8 khi tuyến FP32")
tk = []
for l in range(T):
    c = [0] * 256; ca = [0] * 256; cb = [0] * 256
    for u in A:
        for e in u[l][:8]: ca[e] += 1
    for u in B:
        for e in u[l][:8]: cb[e] += 1
    c = [i + j for i, j in zip(ca, cb)]; s = sum(c); H = -sum(v / s * math.log(v / s) for v in c if v)
    tr = [len(set(Y[i][l][:8]) & set(Y[i - 1][l][:8])) for Y in (A, B) for i in range(1, len(Y)) if i % 255]
    h = [tb([u[l][16] for u in X]), tb([u[l][8] for u in X]), tb([u[l][15] for u in X]), tb([u[l][17] for u in X]), tb([u[l][18] for u in X]), tb([u[l][19] for u in X]), sum(v > 0 for v in c), math.exp(H), sum(sorted(c)[-26:]) / s, tb(tr), sum(i * j for i, j in zip(ca, cb)) / math.sqrt(sum(i * i for i in ca) * sum(j * j for j in cb)), tb([set(u[l][:8]) == set(u[l][20:28]) for u in X])]
    tk.append(h); print(f"tang {l:2d} | {h[0]:.3f} | {h[1]:.3f} {h[2]:.3f} | {h[3]:.3f} | {h[4]:.4f} {h[5]:.4f} | {h[6]} | {h[7]:.1f} | {h[8]:.3f} | {h[9]:.2f} | {h[10]:.3f} | {h[11]:.3f}")
print("trung bình   |", " ".join(f"{tb([h[j] for h in tk]):.3f}" for j in range(12)))
giong = tb([len(set(u[l][:8]) & set(u[l][20:28])) for u in X for l in range(T)]) / 8; print(f"tuyến Q8_0 và FP32 trùng {giong:.4f} số chuyên gia")
print("# số chuyên gia khác nhau (trên 10.240) sau N token của một văn bản, trung bình 8 văn bản")
for N in (1, 2, 4, 8, 16, 32, 64, 128, 255):
    r = [len({(l, e) for i in range(k, k + N) for l in range(T) for e in Y[i][l][:8]}) for Y in (A, B) for k in range(0, len(Y), 255)]; print("N", N, f"{tb(r):.0f}", f"{tb(r) / 10240:.4f}")
print("sau cả 2.040 token:", len({(l, e) for u in X for l in range(T) for e in u[l][:8]}), "| chỉ tiếng Anh", len({(l, e) for u in A for l in range(T) for e in u[l][:8]}), "| chỉ tiếng Việt", len({(l, e) for u in B for l in range(T) for e in u[l][:8]}))
print("== Engram")
for ten, tt in (("Anh", sys.argv[1]), ("Việt", sys.argv[2])):
    tt = tt.replace("moe_", "eng_"); d = open(tt + ".eng", "rb").read(); g = [struct.unpack_from("<16i16f", d, 128 * i)[16:] for i in range(len(d) // 128)]
    for c in range(4):
        a = sorted(u[4 + c] for u in g); print(ten, f"nhánh {c}: s TB {tb([u[c] for u in g]):.3f}, alpha TB {tb(a):.3f}, 10% {a[len(a) // 10]:.3f}, trung vị {a[len(a) // 2]:.3f}, 90% {a[len(a) * 9 // 10]:.3f}; rms nhánh trước khi chèn {tb([u[8 + c] for u in g]):.4f}, rms phần chèn {tb([u[12 + c] for u in g]):.4f}")
