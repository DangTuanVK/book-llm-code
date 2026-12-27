# Mô phỏng từng bước ba lệnh vector trên số nguyên: vpdpbusd, vpmaddubsw, vpsignb.
# Chạy: python3.11 khoi_32.py
def bao(v, bit):                       # quấn vòng về số có dấu bit bit
    v &= (1 << bit) - 1
    return v - (1 << bit) if v >> (bit - 1) else v
def kep(v, bit): return max(-(1 << (bit - 1)), min((1 << (bit - 1)) - 1, v))   # bão hòa
def dpbusd(s, u, i):                   # u: byte không dấu, i: byte có dấu, s: các làn 32 bit
    assert all(0 <= a <= 255 for a in u) and all(-128 <= b <= 127 for b in i)
    return [bao(s[k] + sum(u[4*k+j] * i[4*k+j] for j in range(4)), 32) for k in range(len(s))]
def maddubs(u, i): return [kep(u[2*k] * i[2*k] + u[2*k+1] * i[2*k+1], 16) for k in range(len(u) // 2)]
def madd1(w): return [w[2*k] + w[2*k+1] for k in range(len(w) // 2)]
def sign(a, b): return [bao(-x, 8) if y < 0 else 0 if y == 0 else x for x, y in zip(a, b)]
khong = lambda i: [b & 255 for b in i]  # đọc lại cùng byte như số không dấu

w = [5, -2, 1, 7, -4, 3, -1, 4]; x = [42, -85, 21, 42, 85, -42, 127, 21]   # mã w của Bảng 5.1, x lượng tử 8 bit
dung = sum(a * b for a, b in zip(w, x)); print("w =", w, " x =", x, " tích đúng =", dung)
print("coi w là không dấu:", khong(w), "->", dpbusd([0, 0], khong(w), x), "tổng", sum(dpbusd([0, 0], khong(w), x)))
b = [a + 8 for a in w]; P = dpbusd([0, 0], b, x); print("dịch 8:", b, "->", P, " S =", sum(x), " P - 8S =", sum(P) - 8 * sum(x))
ax = [abs(v) for v in x]; sw = sign(w, x); P = dpbusd([0, 0], ax, sw); print("chuyển dấu: |x| =", ax, " sign(w,x) =", sw, "->", P, "tổng", sum(P))
print("maddubs:", maddubs(ax, sw), "-> madd với 1:", madd1(maddubs(ax, sw)))
print("\nbão hòa của maddubs, hai cặp (|x|, w):")
for u, i in (([127, 127], [127, 127]), ([255, 255], [127, 127]), ([255, 255], [-128, -128])): print(" ", u, i, "đúng", sum(a * b for a, b in zip(u, i)), "maddubs", maddubs(u, i)[0])
print("4 bit, dịch 8:", maddubs([15, 15], [127, 127])[0], " 6 bit, dịch 32:", maddubs([63, 63], [127, 127])[0], " giới hạn 32767")
print("\nw = -128, x = -127: đúng", 128 * 127, " sign ->", sign([-128], [-127])[0], " tích", 127 * sign([-128], [-127])[0], "; kẹp w về -127 ->", 127 * sign([-127], [-127])[0])
print("số lần cộng dồn trước khi tràn 32 bit: 8 bit x 8 bit", (2**31 - 1) // (4 * 127 * 127), "; 4 bit x 8 bit", (2**31 - 1) // (4 * 15 * 127))
