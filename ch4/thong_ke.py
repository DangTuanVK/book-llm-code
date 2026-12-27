"""Đếm token, âm tiết và ký tự trên ngữ liệu song song."""
import collections, sys
from bpe import Tokenizer, tach
from ngu_lieu import doan
tk = Tokenizer(sys.argv[1]); en, vi, nfd = doan()
print(f"{'':10}{'từ':>8}{'ký tự':>9}{'byte':>9}{'token':>8}{'token/từ':>10}{'ký tự/token':>13}{'byte/token':>12}")
G = {}
for ten, d in (("Anh", en), ("Việt NFC", vi), ("Việt NFD", nfd)):
    tu = sum(len(s.split()) for s in d); kt = sum(map(len, d)); by = sum(len(s.encode()) for s in d); ids = [tk.ma_hoa(s) for s in d]; n = sum(map(len, ids)); G[ten] = n, ids
    print(f"{ten:10}{tu:8}{kt:9}{by:9}{n:8}{n / tu:10.3f}{kt / n:13.2f}{by / n:12.2f}")
print("tỉ số token Việt/Anh:", round(G["Việt NFC"][0] / G["Anh"][0], 3), " NFD/NFC:", round(G["Việt NFD"][0] / G["Việt NFC"][0], 3))
r = sorted(len(a) / len(b) for a, b in zip(G["Việt NFC"][1], G["Anh"][1])); print("tỉ số từng đoạn: nhỏ nhất, trung vị, lớn nhất", [round(r[i], 2) for i in (0, len(r) // 2, -1)])
for ten, d in (("Anh", en), ("Việt NFC", vi)):
    c = collections.Counter(); hiem = collections.Counter()
    for s in d:
        for m in tach(s):
            if any(x.isalpha() for x in m):
                k = len(tk.ma_hoa(m)); c[k] += 1
                if k >= 3: hiem[m.strip()] += 1
    t = sum(c.values()); print(ten, "số token mỗi từ:", {k: f"{100 * v / t:.1f}%" for k, v in sorted(c.items())}, "| hay gặp có từ 3 token:", hiem.most_common(14))
dung = collections.Counter(i for x in G["Việt NFC"][1] for i in x); print("số token khác nhau được dùng: Việt", len(dung), " Anh", len({i for x in G["Anh"][1] for i in x}))
print("token Việt hay gặp:", [(i, tk.byte(i).decode("utf-8", "replace"), n) for i, n in dung.most_common(12)])
