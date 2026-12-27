"""Ví dụ ba token của chương 1 đi hết hàm gpt: kết nối dư, MLP bốn nơ-ron, đầu ra, softmax."""
import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ("ch1", "chung")]
from ba_token import SD, TU, nap, so

SD2 = {**SD, "layer0.mlp_fc1": [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, -1], [-1, 0, 0, 0]],
       "layer0.mlp_fc2": [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
       "lm_head": [[1, 0, -1, 0], [0, 1, 0, 1], [1, 0, 0, -1]]}
f = lambda v: "(" + "; ".join(f"{x:.4f}" for x in so(v)) + ")"
if __name__ == "__main__":
    ns = nap(SD2, n_embd=4, n_head=2); goc = {k: ns[k] for k in ("linear", "rmsnorm", "softmax")}; ghi = []
    for k in goc:
        ns[k] = (lambda k: lambda *a: (lambda r: (ghi.append((k, so(a[0]), so(r))), r)[1])(goc[k](*a)))(k)
    K, V = [[]], [[]]
    for pos in range(3):
        ghi.clear(); lg = ns["gpt"](pos, pos, K, V)
        print(f"[{pos}] {TU[pos]}")
        for ten, vao, ra in ghi:
            print(f"   {ten:8} {f(vao)} -> {f(ra)}")
        print("   xác suất:", ", ".join(f"{t} {p:.4f}" for t, p in zip(TU, so(goc["softmax"](lg)))))
