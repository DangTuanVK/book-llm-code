"""Hàm gpt viết lại cho suy luận: số thực thường, ma trận phẳng theo hàng, cache cấp phát sẵn."""
import math


def rmsnorm(x):
    s = (sum(a * a for a in x) / len(x) + 1e-5) ** -0.5
    return [a * s for a in x]


def nhan(W, x):
    return [math.sumprod(h, x) for h in W] if hasattr(math, "sumprod") else [sum(a * b for a, b in zip(h, x)) for h in W]


def softmax(s, nhiet=1.0):
    m = max(s); e = [math.exp((a - m) / nhiet) for a in s]; t = sum(e)
    return [a / t for a in e]


class MoHinh:
    def __init__(self, sd, n_layer, n_head, T_max):
        self.sd, self.L, self.H = sd, n_layer, n_head
        self.d = len(sd["wte"][0]); self.dh = self.d // n_head
        self.K = [[None] * T_max for _ in range(n_layer)]
        self.V = [[None] * T_max for _ in range(n_layer)]

    def buoc(self, t, i, can_logit=True):
        """Xử lý token t ở vị trí i; ghi cache; trả về logit nếu cần."""
        sd, dh = self.sd, self.dh
        x = rmsnorm([a + b for a, b in zip(sd["wte"][t], sd["wpe"][i])])
        for l in range(self.L):
            u = rmsnorm(x)
            q, k, v = (nhan(sd[f"layer{l}.attn_w{c}"], u) for c in "qkv")
            self.K[l][i], self.V[l][i] = k, v
            r = []
            for h in range(0, self.d, dh):
                diem = [sum(q[h + j] * k[h + j] for j in range(dh)) / dh ** 0.5 for k in self.K[l][:i + 1]]
                a = softmax(diem)
                r += [sum(a[s] * self.V[l][s][h + j] for s in range(i + 1)) for j in range(dh)]
            x = [a + b for a, b in zip(nhan(sd[f"layer{l}.attn_wo"], r), x)]
            m = [max(0.0, a) for a in nhan(sd[f"layer{l}.mlp_fc1"], rmsnorm(x))]
            x = [a + b for a, b in zip(nhan(sd[f"layer{l}.mlp_fc2"], m), x)]
        return nhan(sd["lm_head"], x) if can_logit else None
