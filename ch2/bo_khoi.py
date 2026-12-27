"""Cross-entropy trên 600 tên khi bỏ MLP, bỏ kết nối dư, bỏ chuẩn hóa; tỉ lệ nơ-ron ReLU bằng 0."""
import multiprocessing as mp, os, random, tempfile
from chung2 import *
import chung2
ten = [l.strip() for l in open(os.path.join(mh.GOC, "input.txt")) if l.strip()]; random.seed(7); MAU = random.sample(ten, 600)
SUA = {"nguyên bản": [], "bỏ MLP": [("x = linear(x, state_dict[f'layer{li}.mlp_fc2'])", "x = [xi * 0 for xi in x[:n_embd]]")],
       "bỏ ReLU": [("x = [xi.relu() for xi in x]", "x = x")],
       "bỏ kết nối dư của MLP": [("x = [a + b for a, b in zip(x, x_residual)]\n\n", "x = x\n\n")],
       "bỏ RMSNorm trước MLP": [("x_residual = x\n        x = rmsnorm(x)\n        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])", "x_residual = x\n        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])")]}
def do(c):
    s = open(mh.TEP).read()
    for a, b in SUA[c]:
        assert s.count(a) == 1, (c, s.count(a)); s = s.replace(a, b)
    f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False); f.write(s); f.close(); mh.TEP = f.name
    ns = mo_hinh(); os.unlink(f.name); ds = []; z = [0, 0]
    if c == "nguyên bản":
        r = ns["Value"].relu
        def relu(v): z[0] += v.data <= 0; z[1] += 1; return r(v)
        ns["Value"].relu = relu
    for t in MAU:
        tok = [BOS] + [CHU.index(x) for x in t] + [BOS]; K, V = [[]], [[]]
        for pos in range(min(16, len(tok) - 1)):
            p = softmax(mh.so(ns["gpt"](tok[pos], pos, K, V))); ds.append(-math.log(max(p[tok[pos + 1]], 1e-300)))
    return c, ds, z
if __name__ == "__main__":
    with mp.Pool(5) as p: R = p.map(do, SUA, chunksize=1)
    g = R[0][1]; n = len(g)
    for c, ds, z in R:
        h = [a - b for a, b in zip(ds, g)]; tb = sum(h) / n; se = math.sqrt(sum((x - tb) ** 2 for x in h) / (n - 1) / n)
        print(f"{c:24} L = {sum(ds) / n:.4f}, tăng {tb:+.4f} ± {1.96 * se:.4f}")
    print(f"tỉ lệ nơ-ron bằng 0 sau ReLU: {R[0][2][0] / R[0][2][1]:.3f}")
