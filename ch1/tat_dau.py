"""Cross-entropy trên 600 tên khi tắt từng đầu attention, bỏ vị trí hoặc bỏ phép chia tỉ lệ.

Mỗi cấu hình chạy hàm gpt nguyên bản, trừ cấu hình 'không chia' sửa một chỗ ở dòng 129."""
import json, math, multiprocessing as mp, os, random, sys, tempfile
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(D, "..", "chung"))
import microgpt_ham as mh
TS = os.environ.get("TRONG_SO", "trong_so.json")  # tệp trọng số trong code/chung
m = json.load(open(os.path.join(D, "..", "chung", TS)))
ten = [l.strip() for l in open(os.path.join(mh.GOC, "input.txt")) if l.strip()]
random.seed(7); MAU = random.sample(ten, 600)


def do(cau_hinh):
    sd = {k: [list(h) for h in w] for k, w in m["state_dict"].items()}
    dh = m["n_embd"] // m["n_head"]
    if cau_hinh.startswith("tắt"):
        dau = range(4) if "mọi" in cau_hinh else [int(cau_hinh[-1]) - 1]
        for hang in sd["layer0.attn_wo"]:  # cột của W_O ứng với đoạn của đầu bị tắt
            for h in dau:
                hang[h * dh:(h + 1) * dh] = [0.0] * dh
    if cau_hinh == "bỏ vị trí":
        sd["wpe"] = [[0.0] * m["n_embd"] for _ in sd["wpe"]]
    if cau_hinh == "không chia":
        s = open(mh.TEP).read(); a = " / head_dim**0.5 for t"; assert s.count(a) == 1
        f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False); f.write(s.replace(a, " for t")); f.close(); mh.TEP = f.name
    ns = mh.nap(sd, m["n_layer"], m["n_embd"], m["n_head"])
    ds = []
    for t in MAU:
        tok = [26] + [m["uchars"].index(c) for c in t] + [26]
        K, V = [[]], [[]]
        for pos in range(min(m["block_size"], len(tok) - 1)):
            lg = mh.so(ns["gpt"](tok[pos], pos, K, V)); mx = max(lg)
            ds.append(-lg[tok[pos + 1]] + mx + math.log(sum(math.exp(x - mx) for x in lg)))
    if cau_hinh == "không chia":
        os.unlink(mh.TEP)
    return cau_hinh, ds


if __name__ == "__main__":
    CH = ["nguyên bản", "tắt đầu 1", "tắt đầu 2", "tắt đầu 3", "tắt đầu 4", "tắt mọi đầu", "bỏ vị trí", "không chia"]
    with mp.Pool(8) as p:
        kq = dict(p.map(do, CH, chunksize=1))
    g = kq["nguyên bản"]; n = len(g)
    for c in CH:
        h = [a - b for a, b in zip(kq[c], g)]; tb = sum(h) / n
        se = math.sqrt(sum((x - tb) ** 2 for x in h) / (n - 1) / n)
        print(f"{c:12} L = {sum(kq[c]) / n:.4f}  tăng {tb:+.4f} ± {1.96 * se:.4f}  ({n} token)")
