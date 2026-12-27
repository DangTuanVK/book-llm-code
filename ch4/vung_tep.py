"""Kích thước các vùng của tệp GGUF, căn lề, và địa chỉ một hàng của ma trận embedding."""
import math, os, struct, sys
from bpe import doc_gguf
TEP = sys.argv[1]; BYTE_KHOI = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18), 23: (256, 136), 30: (1, 2)}
f = open(TEP, "rb"); d = lambda c: struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]
xau = lambda: f.read(d("Q")); CO = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def bo_qua(k):
    if k == 8: xau()
    elif k == 9:
        c, n = d("I"), d("Q")
        for _ in range(n): bo_qua(c)
    else: f.seek(CO[k], 1)
f.read(8); nt, nk = d("Q"), d("Q"); print("tensor", nt, "cặp khóa", nk, "| đầu tệp 24 byte")
tk = []
for _ in range(nk):
    a = f.tell(); k = xau().decode(); bo_qua(d("I")); tk.append((f.tell() - a, k))
m = f.tell(); print("metadata", m - 24, "byte; lớn nhất:", sorted(tk, reverse=True)[:4], "| còn lại", m - 24 - sum(x for x, _ in sorted(tk, reverse=True)[:3]))
for _ in range(nt): xau(); f.seek(8 * d("I") + 12, 1)
p = f.tell(); meta, ts, goc = doc_gguf(TEP); print("bảng tensor", p - m, "byte, kết thúc ở", p, "| đệm", goc - p, "| dữ liệu từ", goc)
ts.sort(key=lambda t: t[3]); co = lambda t: math.prod(t[1]) // BYTE_KHOI[t[2]][0] * BYTE_KHOI[t[2]][1]
print("mọi tensor căn 32 byte:", all(t[3] % 32 == 0 for t in ts), "| khe giữa hai tensor:", {b[3] - a[3] - co(a) for a, b in zip(ts, ts[1:])}, "| cuối tensor cuối", goc + ts[-1][3] + co(ts[-1]), "= kích thước tệp", os.path.getsize(TEP))
for t in [t for t in ts if t[0] in ("blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp_shexp.weight", "blk.0.hc_attn_down_inject.weight", "token_embd.weight", "output.weight")]: print(t, co(t), "byte")
e = next(t for t in ts if t[0] == "token_embd.weight"); h = co(e) // e[1][1]
for i in (169833,): a = goc + e[3] + i * h; print("hàng", i, "dài", h, "byte ở", a, "= trang", a // 4096, "độ lệch", a % 4096, "-> đến", (a + h - 1) // 4096, (a + h - 1) % 4096)
