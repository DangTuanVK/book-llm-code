"""Hàm băm n-gram của Engram theo transformers: tính lại hệ số nhân và kích thước 16 bảng từ hạt giống 1234, so với metadata GGUF,
băm từng bước một cụm ba token, và so 16 hàng với engine trên các token do theo_doi ghi.
Dùng: bam.py MÔ_HÌNH.gguf [TIỀN_TỐ...]   (TIỀN_TỐ.eng, TIỀN_TỐ.tok)"""
import math, os, struct, sys
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ch4"))
from bpe import Tokenizer
M64 = (1 << 64) - 1; GAMMA = 0x9E3779B97F4A7C15; V = 248320; EOS = 248044
def splitmix64(x):
    x = (x + GAMMA) & M64; x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64; x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64; return x ^ (x >> 31)
def he_so(hat=1234, n=3, tang=0):
    nua = max(1, ((1 << 63) - 1) // V // 2); return [2 * (splitmix64((hat + 10007 * tang + GAMMA * (i + 1)) & M64) % nua) + 1 for i in range(n)]
def nguyen_to(p): return p > 1 and all(p % d for d in range(2, math.isqrt(p) + 1))
def bang(goc=10_000_000, n=16):
    ra, p = [], goc - 1
    while len(ra) < n:
        p += 1
        if nguyen_to(p): ra.append(p)
    return ra
A, P = he_so(), bang(); O = [sum(P[:i]) for i in range(16)]
def hang(t0, t1, t2):
    h2 = t0 * A[0] ^ t1 * A[1]; h3 = h2 ^ t2 * A[2]; return [(h2 if i < 8 else h3) % P[i] + O[i] for i in range(16)]
if __name__ == "__main__":
    tk = Tokenizer(sys.argv[1]); m = tk.meta; k = "qwen4exp.ple."
    print("hệ số nhân", A, "khớp GGUF:", A == m[k + "layer_multipliers"]); print("số hàng", P, "khớp GGUF:", P == m[k + "head_vocab_sizes"], "| độ lệch khớp:", O == m[k + "head_offsets"], "| tổng", sum(P), "hàng,", sum(P) * 128, "tham số")
    print("tích lớn nhất V x a < 2^63:", (V - 1) * max(A) < 1 << 63)
    for s in ("Thành phố Hồ Chí Minh", "The capital of France"):
        x = tk.ma_hoa(s); print(repr(s), [(i, tk.giai_ma([i])) for i in x]); t2, t1, t0 = x[-3:]
        a, b, c = t0 * A[0], t1 * A[1], t2 * A[2]; print("  t0 a0 =", a, "| t1 a1 =", b, "| t2 a2 =", c, "\n  h2 =", a ^ b, "h3 =", a ^ b ^ c, "\n  hàng", hang(t0, t1, t2), "\n  trong bảng", [h - o for h, o in zip(hang(t0, t1, t2), O)])
    dung = tong = 0; cap, ba = set(), set()
    for tt in sys.argv[2:]:
        t = struct.unpack(f"<{os.path.getsize(tt + '.tok') // 4}i", open(tt + ".tok", "rb").read())[::2]; e = open(tt + ".eng", "rb").read()
        for i, x in enumerate(t):
            j = i % 255; t1 = t[i - 1] if j > 0 else EOS; t2 = t[i - 2] if j > 1 else EOS; h = struct.unpack_from("<16i", e, i * 128); dung += list(h) == hang(x, t1, t2); tong += 1; cap.add((x, t1)); ba.add((x, t1, t2))
    if tong: print(f"16 hàng của engine trùng với bản Python ở {dung}/{tong} token; {len(cap)} cặp và {len(ba)} bộ ba khác nhau")
    # va chạm: nạp n cụm khác nhau vào một bảng 10 triệu hàng
    for n in (10**6, 10**7, 10**8): r = n / 1e7; q = 1 - math.exp(-r); print(f"{n:>11,} cụm: một bảng va chạm {q:.4f}, cả tám bảng cùng va chạm {q ** 8:.2e}")
