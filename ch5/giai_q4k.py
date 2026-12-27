"""Giải nén bằng tay một khối Q4_K (144 byte) và so với trọng số gốc. Dùng: giai_q4k.py TỆP.gguf VỊ_TRÍ TỆP_GỐC.bf16"""
import math, struct, sys
f = open(sys.argv[1], "rb"); f.seek(int(sys.argv[2])); b = f.read(144)
g = open(sys.argv[3], "rb").read(512); goc = [struct.unpack("<f", b"\0\0" + g[2 * i:2 * i + 2])[0] for i in range(256)]
d, dmin = struct.unpack("<2e", b[:4]); s, q = b[4:16], b[16:]
print("16 byte đầu:", b[:16].hex(" ").upper()); print("16 byte tiếp:", b[16:32].hex(" ").upper()); print(f"d = {d:.6g}, dmin = {dmin:.6g}")
ls = [s[j] & 63 for j in range(4)] + [s[j + 8] & 15 | s[j] >> 6 << 4 for j in range(4)]
lm = [s[j + 4] & 63 for j in range(4)] + [s[j + 8] >> 4 | s[j + 4] >> 6 << 4 for j in range(4)]
print("hệ số tỉ lệ 6 bit:", ls); print("hệ số dịch 6 bit: ", lm)
w = []
for j in range(8):
    for i in range(32):
        c = q[j // 2 * 32 + i]; w.append(d * ls[j] * (c >> 4 if j % 2 else c & 15) - dmin * lm[j])
print("i   q   giải nén     gốc")
for i in range(8): print(f"{i} {q[i] & 15:3} {w[i]:+.6f} {goc[i]:+.6f} {w[i] - goc[i]:+.6f}")
for j in range(8): print(f"khối con {j}: bước {d * ls[j]:.6f}, giá trị nhỏ nhất {-dmin * lm[j]:+.6f}, sai số lớn nhất {max(abs(a - c) for a, c in zip(w[32 * j:32 * j + 32], goc[32 * j:])):.6f}")
print(f"SNR của khối: {10 * math.log10(sum(c * c for c in goc) / sum((a - c) ** 2 for a, c in zip(w, goc))):.2f} dB")
