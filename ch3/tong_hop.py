"""Trung vị thời gian theo khối và tốc độ đọc hiệu dụng từ ket-qua/thoi_gian.txt."""
import collections, os, re, statistics as st
D = os.path.dirname(os.path.abspath(__file__)); R = collections.defaultdict(list)
for l in open(D + "/ket-qua/thoi_gian.txt"):
    m = re.match(r"t=(\d+) .*?\[([\d.]+) tok/s.*?\| (\d+) tok \| prefill \d+ ms \(([\d.]+) tok/s\) \| dense ([\d.]+) \+ hc ([\d.]+) \+ ple ([\d.]+) \+ moe ([\d.]+) \+ io [\d.]+ \+ lm ([\d.]+)", l)
    if m: R[int(m[1])].append([float(x) for x in m.groups()[1:]])
# MB đọc mỗi token theo dem_byte.py, với các thay đổi khi chạy:
# bỏ bộ chỉ mục QSA (chưa dùng khi giới hạn độ dài <= 2.048); Engram đổi BF16 -> Q4_0 và định tuyến F32 -> Q8_0 khi nạp;
# phép trộn cuối tính vào đầu ra; đầu ra đọc bộ lọc 36,4 MiB và 1.024 hàng Q8_0
cuoi = 2 * 8192 * 256 * 34 / 32 / 1e6
MB = [1077.7 + 315.9 - 10 * 640 * 2048 * 2 / 1e6, 366.4 - cuoi, 10240 * 2048 * 18 / 32 / 1e6, 629.7 + 217.9 - 83.9 * (1 - 34 / 128), 36.4 * 1.048576 + 1024 * 2176 / 1e6 + cuoi]
print("MB mỗi token: dense, hc, ple, moe, lm", [round(x, 1) for x in MB], "tổng", round(sum(MB)))
for t, v in sorted(R.items()):
    q = [st.median(c) for c in zip(*v)]; k = q[3:]
    print(f"{t:2d} luồng, {len(v)} lần: {q[0]:.2f} tok/s ({min(x[0] for x in v):.2f}-{max(x[0] for x in v):.2f}), prefill {q[2]:.1f} | dense {k[0]:.1f} hc {k[1]:.1f} ple {k[2]:.1f} moe {k[3]:.1f} lm {k[4]:.1f} tổng {sum(k):.1f} ms | GB/s:",
          " ".join(f"{m / x:.1f}" for m, x in zip(MB, k)), f"| chung {sum(MB) / sum(k):.1f}")
