"""Mô phỏng các nguồn nháp trên nhật ký của sinh_nhap. Dùng: mo_phong.py NHẬT_KÝ...
Chuỗi sinh tham lam không đổi theo nguồn nháp, nên số token được nhận tính được từ nhật ký mà không cần chạy lại mô hình."""
import sys
P, G = {}, {}
for f in sys.argv[1:]:
    for l in open(f, encoding="utf-8"):
        c = l.rstrip("\n").split("\t")
        if c[0] == "P": n, *t = c[1].split(); P[n] = list(map(int, t))
        elif c[0] == "G": G.setdefault(c[1], []).append((int(c[2]), list(map(int, c[3].split())), list(map(float, c[4].split())), float(c[5])))
        elif c[0] == "E": G.setdefault(c[1], []).append((int(c[2]), [], [], 0.0))
def tra(h, m, K):  # h: lịch sử gồm cả token vừa chọn; trả về độ dài khớp và nháp
    d, tot, vt, lim = h[-12:], 0, -1, max(0, len(h) - 16385)
    for i in range(len(h) - 2, lim + m - 2, -1):
        if h[i] != d[-1]: continue
        k = 1
        while k < min(len(d), i - lim + 1) and h[i - k] == d[-1 - k]: k += 1
        if k >= m and k > tot: tot, vt = k, i
        if tot == len(d): break
    return tot, h[vt + 1:vt + 1 + K] if vt >= 0 else []
def nhap(kieu, h, buoc):
    ht = []
    if kieu[0] in ("hauto", "engine"):
        dai, ht = tra(h, 3, 5); ht = ht[:2 if dai <= 3 else 3 if dai <= 4 else 4 if dai <= 5 else 5]
        if ht or kieu[0] == "hauto": return ht
    _, d, c, _ = buoc
    if kieu[0] == "mtp": return d[:kieu[1]]
    if c[0] < 0.55: return []
    return d[:2] if c[0] >= 0.9 and c[1] >= 0.55 else d[:1]
def chay(ten, kieu):
    h, g, i, luot, de, nhan, khoi = list(P[ten]), G[ten], 0, 0, 0, 0, {}
    while i < len(g) - 1:
        h.append(g[i][0]); d = nhap(kieu, h, g[i]); d = d[:len(g) - 1 - i]; a = 0
        while a < len(d) and d[a] == g[i + 1 + a][0]: a += 1
        h += [x[0] for x in g[i + 1:i + 1 + a]]; i += a + 1; luot += 1; de += len(d); nhan += a; khoi[len(d) + 1] = khoi.get(len(d) + 1, 0) + 1
    return luot, len(g) - 1, de, nhan, khoi
print("nhãn | token | tỉ lệ d1..d4 đúng khi mọi nháp trước đúng | trung bình beta | hậu tố, MTP 1..4, engine: token mỗi lượt")
tong = {}; K = [("hauto",), ("mtp", 1), ("mtp", 2), ("mtp", 3), ("mtp", 4), ("engine",)]; D = [[0, 0] for _ in range(4)]
for n, g in G.items():
    r = [[0, 0] for _ in range(4)]
    for i in range(len(g) - 1):
        for k in range(4):
            if i + 1 + k >= len(g): break
            r[k][1] += 1
            if g[i][1][k] != g[i + 1 + k][0]: break
            r[k][0] += 1
    for a, b in zip(D, r): a[0] += b[0]; a[1] += b[1]
    s = []
    for k in K:
        x = chay(n, k); t = tong.setdefault(k, [0, 0, 0, 0, {}])
        for j in range(4): t[j] += x[j]
        for b, c in x[4].items(): t[4][b] = t[4].get(b, 0) + c
        s.append(f"{x[1] / x[0]:.2f}" + (f" ({x[3]}/{x[2]})" if k[0] != "mtp" else ""))
    print(n, "|", len(g) - 1, "|", " ".join(f"{100 * a / max(b, 1):.1f}" for a, b in r), "|", f"{sum(x[3] for x in g[:-1]) / (len(g) - 1):.3f}", "|", ", ".join(s))
print("chung |", sum(len(g) - 1 for g in G.values()), "|", " ".join(f"{100 * a / b:.1f}" for a, b in D), "| |", ", ".join(f"{t[1] / t[0]:.2f}" for t in tong.values()))
for k, t in tong.items(): print("  ", *k, "| lượt", t[0], "| đề xuất", t[2], "nhận", t[3], "| phân bố B:", dict(sorted(t[4].items())))
for lo, hi in ((0, .3), (.3, .55), (.55, .75), (.75, .9), (.9, .99), (.99, 1.01)):
    x = [g[i][1][0] == g[i + 1][0] for g in G.values() for i in range(len(g) - 1) if lo <= g[i][2][0] < hi]
    if x: print(f"xác suất nháp từ {lo} đến {hi}: {len(x)} vị trí, đúng {100 * sum(x) / len(x):.1f}%")
