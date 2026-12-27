"""So với trọng số gốc: (1) hàng Engram trong GGUF, (2) bộ định tuyến ở tầng 3 và 23, tính 64 bit trên đầu vào do engine tạo ra.
Dùng: doi_chieu.py THƯ_MỤC_GỐC ENGRAM.gguf SỐ_VECTOR TIỀN_TỐ..."""
import math, os, struct, sys
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ch4"))
from bpe import doc_gguf
bf = lambda b: [struct.unpack("<f", b"\0\0" + b[i:i + 2])[0] for i in range(0, len(b), 2)]
G, E, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); m, ts, dau = doc_gguf(E); ten, ch, kieu, lech = next(t for t in ts if t[0] == "per_layer_token_embd.weight"); print(ten, ch, "kiểu", kieu)
f = open(E, "rb"); d = open(G + "/engram.bin", "rb").read(); S = R = 0; mx = 0
for i in range(0, len(d), 260):
    h = struct.unpack_from("<i", d, i)[0]; x = bf(d[i + 4:i + 260]); f.seek(dau + lech + h * 136); q = f.read(136); y = []
    for k in range(4): s = struct.unpack_from("<e", q, 34 * k)[0]; y += [s * v for v in struct.unpack_from("<32b", q, 34 * k + 2)]
    S += sum(a * a for a in x); R += sum((a - b) ** 2 for a, b in zip(x, y)); mx = max(mx, max(map(abs, x)))
print(f"{len(d) // 260} hàng Engram: SNR {10 * math.log10(S / R):.1f} dB, rms {math.sqrt(S / (len(d) // 260 * 128)):.4f}, |x| lớn nhất {mx:.3f}")
for vt, l in enumerate((3, 23)):
    w = bf(open(f"{G}/{l}.gate.weight.bf16", "rb").read()); W = [w[2048 * e:2048 * e + 2048] for e in range(256)]; c = bf(open(f"{G}/{l}.shared_expert_gate.weight.bf16", "rb").read()); n = tap = giong = 0; ew = eg = 0; thieu = []
    for tt in sys.argv[4:]:
        fx, fm = open(tt + ".xm", "rb"), open(tt + ".moe", "rb"); tong = os.path.getsize(tt + ".moe") // 3200; buoc = max(1, tong // N)
        for i in range(0, N * buoc, buoc):
            fx.seek((2 * i + vt) * 8192); x = struct.unpack("<2048f", fx.read(8192)); fm.seek((40 * i + l) * 80); u = struct.unpack("<8h12f8h", fm.read(80)); z = [sum(map(float.__mul__, r, x)) for r in W]; t = sorted(range(256), key=lambda e: -z[e]); k = [math.exp(z[e] - z[t[0]]) for e in t[:8]]; k = [v / sum(k) for v in k]
            n += 1; g = len(set(t[:8]) & set(u[:8])); tap += g == 8; giong += g; eg = max(eg, abs(1 / (1 + math.exp(-sum(map(float.__mul__, c, x)))) - u[17])); ew = max([ew] + [abs(k[t.index(e)] - u[8 + j]) for j, e in enumerate(u[:8]) if e in t[:8]]); thieu += [z[t[7]] - z[e] for e in u[:8] if e not in t[:8]]
    print(f"tầng {l}: {n} token, trùng cả tám chuyên gia {tap / n:.3f}, trùng {giong / n / 8:.4f} số chuyên gia; trọng số lệch tối đa {ew:.4f}, cổng dùng chung lệch tối đa {eg:.4f}; khoảng cách logit lớn nhất của chuyên gia chọn khác {max(thieu, default=0):.4f}")
