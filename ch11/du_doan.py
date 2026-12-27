"""Dự đoán thời gian một token từ các phép đo riêng lẻ: T = tổng(byte / tốc độ kernel) + (số vùng song song) x a + phần tuần tự. So với engine."""
import re, pathlib
K = pathlib.Path(__file__).parent; R = K / "ket-qua"
# tốc độ kernel từ bộ nhớ chính (chương 10), GB/s theo kiểu và số luồng
v, t = {}, 0
for l in open(K / "../ch10/ket-qua/kernel_ram.txt"):
    if l.startswith("##"): t = int(l.split()[1]); continue
    c = l.split("|")
    if len(c) == 3 and c[0].strip().endswith("engine"): v.setdefault((c[0].split()[0], t), []).append(float(c[2].split()[0]))
v = {k: sum(x) / len(x) for k, x in v.items()}
# a và B' : đường thẳng qua các ma trận 128 đến 2.048 hàng (bình phương tối thiểu theo sai số tương đối)
diem = {}
for l in open(R / "rao.txt"):
    m = re.match(r"\s*(\d+) luồng \|\s*(\d+) hàng \|\s*([\d.]+) KB \|\s*([\d.]+) us", l)
    if m: diem.setdefault(int(m[1]), []).append((int(m[2]), float(m[3]), float(m[4])))
def khop(p):
    w = [1 / y**2 for _, _, y in p]; X = [x for _, x, _ in p]; Y = [y for _, _, y in p]; W = sum(w); mx = sum(a * b for a, b in zip(w, X)) / W; my = sum(a * b for a, b in zip(w, Y)) / W
    b = sum(a * (x - mx) * (y - my) for a, x, y in zip(w, X, Y)) / sum(a * (x - mx) ** 2 for a, x in zip(w, X)); return my - b * mx, 1 / b
a = {}
for n, p in diem.items(): a[n], bb = khop([q for q in p if 128 <= q[0] <= 2048]); print(f"{n:2d} luồng: a = {a[n]:.2f} us, B' = {bb:.1f} GB/s")
# MB của các chuyên gia theo kiểu (Bảng ch5-dung-luong, 8/256) và của chuyên gia dùng chung (Q8_0)
moe = {"Q5_K": 9797.0 / 32, "Q4_K": 7247.8 / 32, "IQ4_XS": 2281.7 / 32, "Q6_K": 1761.6 / 32, "Q8_0": 786.0 - (9797.0 + 7247.8 + 2281.7 + 1761.6) / 32}
SILU = float(re.search(r"SiLU 512 số: ([\d.]+)", open(R / "moe_song.txt").read())[1]) * 360 / 1000
do = {}
for l in open(R / "engine_luong.txt"):
    m = re.match(r"(\d+) luồng \| hai pha (\d) .*?\[([\d.]+) tok/s.*dense ([\d.]+) \+ hc ([\d.]+) \+ ple ([\d.]+) \+ moe ([\d.]+) \+ io [\d.]+ \+ lm ([\d.]+)", l)
    if m: do.setdefault((int(m[1]), int(m[2])), []).append([float(x) for x in m.groups()[2:]])
do = {k: [sum(c) / len(c) for c in zip(*x)] for k, x in do.items()}
for n in 1, 4, 8, 16, 24:
    q8 = v["Q8_0", n]; tm = sum(mb / v[k, n] for k, mb in moe.items()); d = 1367.4 / q8 + 130 * a[n] / 1000; h = 361.9 / q8 + 80 * a[n] / 1000
    m0 = tm + 1120 * a[n] / 1000 + SILU; m1 = tm + 80 * a[n] / 1000 + SILU / min(n, 9); g, g1 = do[n, 0], do[n, 1]
    print(f"{n:2d} luồng | DeltaNet, QSA {d:5.1f} / {g[1]:5.1f} | Gated Residual {h:4.1f} / {g[2]:4.1f} | MoE gốc: đọc {tm:4.1f} + khởi động {1120 * a[n] / 1000:4.1f} + tuần tự {SILU:.1f} = {m0:5.1f} / {g[4]:5.1f} | MoE hai pha {m1:5.1f} / {g1[4]:5.1f} ms (dự đoán / đo)")
