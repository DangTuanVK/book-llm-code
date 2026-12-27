"""Vì sao chia cho căn d_h: trọng số lớn nhất của softmax khi có và không chia, và ví dụ tràn số."""
import math, os, random, statistics as st, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chung"))
from microgpt_ham import nap, so

ns = nap(); V = ns["Value"]; sm = lambda s: so(ns["softmax"]([V(x) for x in s]))
print("softmax(2; 1; 0) =", [round(x, 4) for x in sm([2, 1, 0])])
print("softmax(102; 101; 100) =", [round(x, 4) for x in sm([102, 101, 100])])
for he_so in (0.5, 2, 4):
    print(f"softmax({he_so} * (2; 1; 0)) =", [round(x, 4) for x in sm([2 * he_so, he_so, 0])])
try:
    math.exp(1000)
except OverflowError as e:
    print("math.exp(1000):", e)
print("softmax(1000; 999; 998) =", [round(x, 4) for x in sm([1000, 999, 998])])
random.seed(1)
print("16 khóa ngẫu nhiên, 2.000 lần thử, trung bình của trọng số lớn nhất:")
for d in (4, 16, 64, 256):
    tich, co, khong = [], [], []
    for _ in range(2000 if d < 256 else 500):
        q = [random.gauss(0, 1) for _ in range(d)]
        s = [sum(a * random.gauss(0, 1) for a in q) for _ in range(16)]
        tich += s
        co.append(max(sm([x / d ** 0.5 for x in s]))); khong.append(max(sm(s)))
    print(f"d_h = {d:3d}: phương sai tích {st.pvariance(tich):6.1f}; có chia {st.mean(co):.3f}; không chia {st.mean(khong):.3f}")
