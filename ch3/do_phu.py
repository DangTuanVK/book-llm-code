"""Ước lượng phần chuyên gia đã được nạp từ bộ nhớ thường trú (ket-qua/bo_nho.txt)."""
import os, re
D = os.path.dirname(os.path.abspath(__file__)); MIB = 1.048576
LUON = 1367.4 + 361.9 + (217.9 - 83.9)  # MB luôn đọc qua ánh xạ tệp: DeltaNet, QSA; Gated Residual; chuyên gia chung
for l in open(D + "/ket-qua/bo_nho.txt"):
    a, ctx, b = map(float, re.search(r"VmRSS: ([\d.]+) MiB.*ctx (\d+)/.*VmRSS (\d+) MiB", l).groups()); n = int(ctx) - 1
    e = b * MIB - a * MIB - LUON
    print(f"{n:4d} token: thường trú {b * MIB / 1000:.1f} GB, chuyên gia {e / 1000:.1f} GB = {100 * e / 20149.4:.0f}%; nếu chọn đều ngẫu nhiên {100 * (1 - (31 / 32) ** n):.0f}%")
