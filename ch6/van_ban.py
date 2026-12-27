"""Ghép các đoạn Belebele thành văn bản dài. Dùng: van_ban.py ĐẦU SỐ_VĂN_BẢN  (mỗi văn bản 12 đoạn liền nhau, xen Anh và Việt)"""
import os, sys
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ch4"))
from ngu_lieu import doan
A, V, _ = doan(); d, n = int(sys.argv[1]), int(sys.argv[2])
for i in range(n):
    for ten, X in (("en", A), ("vi", V)): print(ten + "\t" + " ".join(X[d + 12 * i:d + 12 * i + 12]))
