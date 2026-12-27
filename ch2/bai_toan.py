"""Số liệu cho mục Bài toán có lời giải của chương 2."""
from chung2 import softmax
lg = [0.9259, 0.5956, 4.2844]
for T in (0.5, 1, 2): print("T =", T, [round(x, 4) for x in softmax(lg, T)])
c = lambda T: 12 * 256 + 432 + 2 * T * 16 + 96 + 4 * T
co = sum(map(c, range(1, 17))); kh = sum(c(T) for n in range(1, 17) for T in range(1, n + 1))
print("phép nhân cả chuỗi 16 token: có cache", co, "; tính lại", kh, "; gấp", round(kh / co, 2), "; MLP ở T = 16:", round(2048 / c(16), 3))
