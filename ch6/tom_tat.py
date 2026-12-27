"""Các con số tóm tắt từ ket-qua/theo_doi.txt."""
import os, statistics as st
T = [[[float(x) if i != 2 else x for i, x in enumerate(c.split())] if j == 0 else [float(x) for x in c.split()] for j, c in enumerate(l.split("|"))] for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ket-qua/theo_doi.txt")) if l[0] != "#"]
B = T[:80]; lam = [r[6] for r in B]; phang = [x for r in lam for x in r]
print(f"lambda TB trên 320 hệ số: {st.mean(phang):.3f}; < 0,05: {sum(x < .05 for x in phang)}; 0,05-0,5: {sum(.05 <= x < .5 for x in phang)}; 0,5-1,5: {sum(.5 <= x < 1.5 for x in phang)}; >= 1,5: {sum(x >= 1.5 for x in phang)}")
print("số nhánh có lambda TB >= 0,1 ở mỗi lần chèn:", {n: sum(sum(x >= .1 for x in r) == n for r in lam) for n in range(5)})
for c in range(4): print(f"nhánh {c}: lambda TB >= 0,5 ở {sum(r[c] >= .5 for r in lam)} lần chèn, < 0,05 ở {sum(r[c] < .05 for r in lam)}; rms {T[0][1][c]:.4f} -> {T[80][1][c]:.4f}")
print("sd của lambda theo token, trung vị:", round(st.median(x for r in B for x in r[7]), 4), "; lớn nhất:", max(x for r in B for x in r[7]), "; sd >= 0,2:", sum(x >= .2 for r in B for x in r[7]))
print("cổng TB:", round(st.mean(x for r in T for x in r[4]), 3), "; sd theo token", round(st.mean(r[9][0] for r in T), 3), "; sd theo chiều", round(st.mean(r[10][0] for r in T), 3))
print("nhánh đóng góp nhiều nhất cho x:", {c: sum(max(range(4), key=r[5].__getitem__) == c for r in T) for c in range(4)}, "; phần lớn nhất TB", round(st.mean(max(r[5]) for r in T), 3))
for a, b in ((0, 1), (1, 40), (40, 80)): print(f"cos TB giữa các nhánh, k {a}..{b - 1}:", round(st.mean(r[2][0] for r in T[a:b]), 3))
for c, (a, b) in ((3, (31, 63)), (0, (13, 37))): print(f"nhánh {c}, k {a}..{b}: rms {T[a][1][c]} -> {T[b][1][c]}, tổng lambda TB {sum(r[6][c] for r in T[a:b]):.4f}, phần trong x TB {st.mean(r[5][c] for r in T[a:b]):.3f}")
