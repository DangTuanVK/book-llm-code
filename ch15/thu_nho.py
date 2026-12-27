"""Ví dụ tính tay của chương 15: điểm IDF, xoay lại khóa, hợp trạng thái Gated DeltaNet, chi phí mỗi đoạn."""
import math
idf = lambda df, n: math.log(1 + n / (1 + df)); nhan = lambda A, x: [sum(a * b for a, b in zip(r, x)) for r in A]; cham = lambda a, b: sum(x * y for x, y in zip(a, b)); tron = lambda v, n=4: [round(x, n) for x in v]
print("== điểm của câu 'Máy LT-4170 thay lọc bụi', N = 8 × 16 = 128 cửa sổ"); s = 0
for w, df, h in (("máy", 3, 1), ("thay", 2, 1), ("lọc", 1, 1), ("bụi", 1, 1), ("lt-4170", 1, 2.6)): s += h * idf(df, 128); print(f"{w}: df {df} idf {idf(df, 128):.4f} hệ số {h} đóng góp {h * idf(df, 128):.4f}")
print("tổng", round(s, 4))
print("== xoay lại khóa, một cặp chiều, 0,5 rad mỗi vị trí"); R = lambda a: [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
def lt(x): d = max(map(abs, x)) / 127; return [round(v / d) * d for v in x]
k, q = [1., 2.], [2., 1.]; k2 = nhan(R(1), k); k7 = nhan(R(3.5), k); print("k tại 2:", tron(k2), " k tại 7:", tron(k7))
print("q tại 4 với k tại 2:", round(cham(nhan(R(2), q), k2), 4), "| q tại 9 với k tại 7:", round(cham(nhan(R(4.5), q), k7), 4), "| q tại 9 với khóa cũ chưa xoay lại:", round(cham(nhan(R(4.5), q), k2), 4))
d = lt(nhan(R(3.5), lt(nhan(R(-1), lt(k2))))); print("sai số tương đối sau ba lần lượng tử:", round(math.dist(d, k7) / math.hypot(*k7), 5), " sau một lần:", round(math.dist(lt(k7), k7) / math.hypot(*k7), 5))
print("== hợp trạng thái S <- rho S (I - b k k^T) + b v k^T, rho = 0,9, b = 0,5, S là vectơ hàng")
def buoc(S, k, v, b=.5, r=.9): t = cham(S, k); return [r * (s - b * t * x) + b * v * x for s, x in zip(S, k)]
def f(S, X):
    for x in X: S = buoc(S, *x)
    return S
A, B = [([1., 0.], 2.), ([.6, .8], 1.)], [([0., 1.], 3.), ([.8, .6], -1.)]; SA, SB, SAB = f([0, 0], A), f([0, 0], B), f(f([0, 0], A), B)
M = [f(e, [(k, 0.) for k, _ in B]) for e in ([1., 0.], [0., 1.])]; hop = [sum(SA[i] * M[i][j] for i in (0, 1)) + SB[j] for j in (0, 1)]
print("S_A", tron(SA), "S_B", tron(SB), "M_B", [tron(r) for r in M]); print("S_AB", tron(SAB), "S_A M_B + S_B", tron(hop), "S_A + S_B", tron([a + b for a, b in zip(SA, SB)]))
print("== chi phí"); kv = 10 * 2 * (2 * 256 + 2 * 2); st = 30 * 32 * 128 * 128 * 2; print(f"KV {kv} byte mỗi token = {kv / 1024:.2f} KiB; đoạn 160 token {160 * kv / 2**20:.2f} MiB; trạng thái {st / 2**20:.0f} MiB = {st / kv:.0f} token KV")
print("tệp .engram_delta 4096 xô:", 4096 * 4096 / 2**20, "MiB; phần dùng mỗi xô", 32 + 2176, "byte,", round((32 + 2176) / 4096 * 100, 1), "%")
print("xác suất một trigram bị trùng xô, n mục trong 4096 xô:", {n: round(1 - (1 - 1 / 4096) ** (n - 1), 3) for n in (400, 1000, 4096, 10000)}, "| số xô có dữ liệu", {n: round(4096 * (1 - (1 - 1 / 4096) ** n)) for n in (400, 1000, 4096, 10000)})
