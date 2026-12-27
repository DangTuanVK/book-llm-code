"""Ví dụ xuyên suốt chương 1: ba token "mèo thích cá", d = 4, hai đầu attention.

Gọi rmsnorm, linear, softmax và gpt của microgpt.py. Các ma trận do sách chọn để tính tay
được, không phải trọng số đã học."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chung"))
from microgpt_ham import nap, so

TU = ["mèo", "thích", "cá"]
SD = {
    "wte": [[1, 2, -2, 1], [4, -1, 0, -1], [3, 3, 2, -4]],
    "wpe": [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]],
    "layer0.attn_wq": [[1, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]],
    "layer0.attn_wk": [[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]],
    "layer0.attn_wv": [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    "layer0.attn_wo": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
}
f = lambda v: "(" + "; ".join(f"{x:.4f}" for x in so(v)) + ")"


def chay(thu_tu=(0, 1, 2), in_ra=True, dung_vi_tri=True):
    """Chạy phần attention cho từng token, trả về đầu ra (sau W_O, trước kết nối dư)."""
    ns = nap(SD, n_embd=4, n_head=2)
    sd, rms, lin, sm = ns["state_dict"], ns["rmsnorm"], ns["linear"], ns["softmax"]
    K, V, ra = [], [], []
    for pos, tok in enumerate(thu_tu):
        e = [t + p * dung_vi_tri for t, p in zip(sd["wte"][tok], sd["wpe"][pos])]
        x = rms(rms(e))
        q, k, v = (lin(x, sd[f"layer0.attn_w{c}"]) for c in "qkv")
        K.append(k); V.append(v)
        if in_ra:
            print(f"\n[{pos}] {TU[tok]}: e = {f(e)}, x = {f(x)}\n    q = {f(q)}, k = {f(k)}, v = {f(v)}")
        o = []
        for h in range(2):
            c = slice(2 * h, 2 * h + 2)
            s = [sum(a * b for a, b in zip(q[c], kt[c])) / 2 ** 0.5 for kt in K]
            w = sm(s)
            r = [sum(w[t] * V[t][c][j] for t in range(len(V))) for j in range(2)]
            o += r
            if in_ra:
                print(f"    đầu {h + 1}: điểm = {f(s)}, trọng số = {f(w)}, ra = {f(r)}")
        ra.append(so(lin(o, sd["layer0.attn_wo"])))
    return ra


def chay_gpt(thu_tu=(0, 1, 2)):
    """Cùng phép tính bằng hàm gpt nguyên bản: MLP bằng 0, lm_head đơn vị, trừ lại phần dư."""
    I = [[float(i == j) for j in range(4)] for i in range(4)]
    ns = nap({**SD, "layer0.mlp_fc1": [[0] * 4] * 16, "layer0.mlp_fc2": [[0] * 16] * 4, "lm_head": I}, n_embd=4, n_head=2)
    keys, values, ra = [[]], [[]], []
    for pos, tok in enumerate(thu_tu):
        e = [t + p for t, p in zip(ns["state_dict"]["wte"][tok], ns["state_dict"]["wpe"][pos])]
        du = so(ns["rmsnorm"](e))
        ra.append([a - b for a, b in zip(so(ns["gpt"](tok, pos, keys, values)), du)])
    return ra


if __name__ == "__main__":
    a, b = chay(), chay_gpt()
    print("\nĐầu ra attention của gpt():", *map(f, b), sep="\n    ")
    print("Sai khác lớn nhất:", f"{max(abs(x - y) for u, v in zip(a, b) for x, y in zip(u, v)):.1e}")
    print("\nBỏ embedding vị trí, đổi chỗ hai token đầu, đầu ra ở 'cá':")
    print("   ", f(chay((0, 1, 2), False, False)[2]), "và", f(chay((1, 0, 2), False, False)[2]))
    print("Giữ embedding vị trí, đổi chỗ hai token đầu:")
    print("   ", f(chay((0, 1, 2), False)[2]), "và", f(chay((1, 0, 2), False)[2]))
    print("Đổi token cuối, đầu ra ở vị trí 0 và 1 có đổi không:", chay((0, 1, 2), False)[:2] != chay((0, 1, 0), False)[:2])
