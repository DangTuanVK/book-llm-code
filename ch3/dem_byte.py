"""Đọc phần đầu của tệp GGUF, cộng số tham số và số byte theo khối, rồi tính số byte đọc cho mỗi token."""
import collections, re, struct, sys
KIEU = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 23: ("IQ4_XS", 256, 136), 20: ("IQ4_NL", 32, 18), 30: ("BF16", 1, 2), 11: ("Q3_K", 256, 110), 26: ("I32", 1, 4), 27: ("I64", 1, 8)}
f = open(sys.argv[1], "rb"); d = lambda c: struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]
xau = lambda: f.read(d("Q")).decode("utf8", "replace")
def gt(t):
    if t == 8: return xau()
    if t == 9: k = d("I"); n = d("Q"); return [gt(k) for _ in range(n)]
    return d("BbHhIif?_Q"[t] if t < 8 else {10: "Q", 11: "q", 12: "d"}[t])
assert f.read(4) == b"GGUF"; d("I"); nt = d("Q"); nk = d("Q")
kv = {}
for _ in range(nk): k = xau(); kv[k] = gt(d("I"))
def khoi(n):
    if re.match(r"blk\.40\.", n): return "MTP (tầng 40)"
    if "ple" in n or "engram" in n: return "Engram"
    if "hc" in n: return "Gated Residual"
    if "exps" in n: return "MoE, 256 chuyên gia"
    if "shexp" in n or "gate_inp" in n: return "MoE, định tuyến và chuyên gia chung"
    if n.startswith("token_embd"): return "Embedding"
    if n.startswith("output"): return "Đầu ra"
    m = re.match(r"blk\.(\d+)\.", n)
    return ("QSA" if int(m[1]) % 4 == 3 else "Gated DeltaNet") if m else "Khác: " + n
P, B, K, T = (collections.defaultdict(collections.Counter) for _ in range(4)); ten = collections.defaultdict(list)
for _ in range(nt):
    n = xau(); sh = [d("Q") for _ in range(d("I"))]; t = d("I"); d("Q")
    so = 1
    for x in sh: so *= x
    k = khoi(n); ki, a, b = KIEU[t]; P[k][""] += so; B[k][""] += so // a * b; K[k][ki] += so
    ten[re.sub(r"blk\.\d+\.", "blk.N.", n) + (" [40]" if n.startswith("blk.40.") else "")].append((sh, ki))
if "-v" in sys.argv:
    for n, l in ten.items(): print(f"{n:42} x{len(l):3} {l[0][0]} {sorted({k for _, k in l})}")
tp = tb = td = 0
print(f"{'khối':40}{'tham số (triệu)':>18}{'MB':>10}{'MB đọc/token':>14}  kiểu")
for k in sorted(P, key=lambda k: -B[k][""]):
    p, b = P[k][""], B[k][""]
    doc = b / 32 if "256" in k else 0 if "MTP" in k else b / sh[0] * 0 if k == "Embedding" else b
    tp += p; tb += b; td += doc
    print(f"{k:40}{p / 1e6:18.2f}{b / 1e6:10.1f}{doc / 1e6:14.1f}  " + ", ".join(f"{a} {100 * c / p:.0f}%" for a, c in K[k].most_common(4)))
print(f"{'tổng':40}{tp / 1e6:18.2f}{tb / 1e6:10.1f}{td / 1e6:14.1f}")
