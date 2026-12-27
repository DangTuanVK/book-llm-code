"""Đếm phép nhân của phần attention trong gpt() khi có KV cache, đối chiếu với công thức của chương."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chung"))
from microgpt_ham import nap

d, H = 16, 4
ns = nap({"wte": [[.1] * d], "wpe": [[.1] * d] * 64, "lm_head": [], "layer0.mlp_fc1": [], "layer0.mlp_fc2": [],
          **{f"layer0.attn_w{c}": [[.1] * d] * d for c in "qkvo"}}, n_embd=d, n_head=H)
V = ns["Value"]; dem = [0]; goc = V.__mul__


def nhan(a, b):
    dem[0] += isinstance(b, V)  # chỉ đếm Value x Value; phép chia tỉ lệ là Value x số
    return goc(a, b)


V.__mul__ = nhan
keys, values = [[]], [[]]
print("T   đếm được   4d^2 + 2Td   ba lần RMSNorm (6d)   chia trong softmax (HT)")
for pos in range(64):
    dem[0] = 0
    try:
        ns["gpt"](0, pos, keys, values)
    except (IndexError, ValueError):
        pass
    T = pos + 1
    if T in (1, 2, 4, 16, 64):
        print(f"{T:<3} {dem[0]:<10} {4 * d * d + 2 * T * d:<12} {dem[0] - 4 * d * d - 2 * T * d - H * T:<21} {H * T}")
