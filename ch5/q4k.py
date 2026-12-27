"""Nén và giải nén Q4_K theo cách của ggml, viết lại bằng Python. Dùng: q4k.py GỐC.bf16 [KHỐI_GGML]"""
import math, struct, sys

tron = lambda v: math.floor(v + 0.5)
fp16 = lambda v: struct.unpack("<e", struct.pack("<e", v))[0]

def tim_buoc(x, w, buoc=20):
    """Bước và giá trị nhỏ nhất của 32 số, cực tiểu tổng sai số bình phương có trọng số w."""
    lo, hi = min(min(x), 0), max(x)
    if hi == lo: return 0.0, -lo
    ma = lambda s: [max(0, min(15, tron(s * (a - lo)))) for a in x]
    loi = lambda d, m, q: sum(c * (d * k + m - a) ** 2 for a, c, k in zip(x, w, q))
    d = (hi - lo) / 15; tot = (loi(d, lo, ma(1 / d)), d, lo)
    sw, sx = sum(w), sum(c * a for a, c in zip(x, w))
    for i in range(buoc + 1 if buoc else 0):
        q = ma((14 + 0.1 * i) / (hi - lo))                       # thử 14; 14,1; ...; 16 bước
        sl = sum(c * k for c, k in zip(w, q)); sl2 = sum(c * k * k for c, k in zip(w, q))
        sxl = sum(c * k * a for a, c, k in zip(x, w, q)); D = sw * sl2 - sl * sl
        if D <= 0: continue
        d, m = (sw * sxl - sx * sl) / D, (sl2 * sx - sl * sxl) / D     # hồi quy tuyến tính
        if m > 0: d, m = sxl / sl2, 0.0
        e = loi(d, m, q)
        if e < tot[0]: tot, lo = (e, d, m), m                     # lần thử sau dùng giá trị nhỏ nhất mới
    return tot[1], -tot[2]

def nen(x, buoc=20, deu=False):
    """256 số thực -> 144 byte."""
    k = [x[32 * j:32 * j + 32] for j in range(8)]; cap = []
    for v in k:
        rms = math.sqrt(sum(a * a for a in v) / 32)
        cap.append(tim_buoc(v, [1.0] * 32 if deu else [rms + abs(a) for a in v], buoc))
    D, M = max(c[0] for c in cap), max(c[1] for c in cap)
    ls = [min(63, tron(63 * c[0] / D)) if D else 0 for c in cap]
    lm = [min(63, tron(63 * c[1] / M)) if M else 0 for c in cap]
    d, dmin = fp16(D / 63), fp16(M / 63)
    q = [[max(0, min(15, tron((a + dmin * lm[j]) / (d * ls[j])))) if d * ls[j] else 0 for a in k[j]] for j in range(8)]
    s = [ls[j] | ls[j + 4] >> 4 << 6 for j in range(4)] + [lm[j] | lm[j + 4] >> 4 << 6 for j in range(4)]
    s += [ls[j + 4] & 15 | (lm[j + 4] & 15) << 4 for j in range(4)]
    return struct.pack("<2e", d, dmin) + bytes(s) + bytes(q[j][i] | q[j + 1][i] << 4 for j in range(0, 8, 2) for i in range(32))

def giai(b):
    """144 byte -> 256 số thực."""
    d, dmin = struct.unpack("<2e", b[:4]); s, q = b[4:16], b[16:]
    ls = [s[j] & 63 for j in range(4)] + [s[j + 8] & 15 | s[j] >> 6 << 4 for j in range(4)]
    lm = [s[j + 4] & 63 for j in range(4)] + [s[j + 8] >> 4 | s[j + 4] >> 6 << 4 for j in range(4)]
    return [d * ls[j] * (q[j // 2 * 32 + i] >> 4 * (j % 2) & 15) - dmin * lm[j] for j in range(8) for i in range(32)]

if __name__ == "__main__":
    N = 200; g = open(sys.argv[1], "rb").read(512 * N)
    x = [struct.unpack("<f", b"\0\0" + g[2 * i:2 * i + 2])[0] for i in range(256 * N)]; k = [x[256 * i:256 * i + 256] for i in range(N)]
    snr = lambda bs: 10 * math.log10(sum(a * a for a in x) / sum((a - b) ** 2 for v, c in zip(k, bs) for a, b in zip(v, giai(c))))
    ta = [nen(v) for v in k]
    print(f"{N} khối, SNR (dB): min-max {snr([nen(v, 0) for v in k]):.2f}; tìm bước, trọng số đều {snr([nen(v, 20, True) for v in k]):.2f}; tìm bước, trọng số của ggml {snr(ta):.2f}")
    if len(sys.argv) > 2:
        lc = open(sys.argv[2], "rb").read(); lc = [lc[144 * i:144 * i + 144] for i in range(N)]
        print(f"so với ggml: SNR {snr(lc):.2f}; {sum(a == b for a, b in zip(ta, lc))}/{N} khối trùng cả 144 byte, {sum(p != r for a, b in zip(ta, lc) for p, r in zip(a, b))} trên {144 * N} byte khác nhau")
