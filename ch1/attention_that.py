"""Trọng số attention của mô hình đã huấn luyện khi đọc một tên, lấy từ hàm gpt nguyên bản."""
import json, os, sys, time
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(D, "..", "chung"))
from microgpt_ham import nap, so

TS = os.environ.get("TRONG_SO", "trong_so.json")  # tệp trọng số trong code/chung
m = json.load(open(os.path.join(D, "..", "chung", TS)))
ns = nap(m["state_dict"], m["n_layer"], m["n_embd"], m["n_head"])
goc, ghi = ns["softmax"], []
ns["softmax"] = lambda s: (ghi.append(so(goc(s))), goc(s))[1]  # ghi lại rồi trả đúng kết quả gốc
ten = sys.argv[1] if len(sys.argv) > 1 else "emma"
tok = [len(m["uchars"])] + [m["uchars"].index(c) for c in ten]
nhan = ["BOS"] + list(ten)
keys, values = [[]], [[]]
for pos, t in enumerate(tok):
    lg = ns["gpt"](t, pos, keys, values)
    p = so(goc(lg))
    top = sorted(range(len(p)), key=lambda i: -p[i])[:3]
    print(f"sau {nhan[pos]!r}:", ", ".join(f"{(m['uchars'] + ['BOS'])[i]} {p[i]:.3f}" for i in top))
for h in range(m["n_head"]):
    print(f"\nđầu {h + 1}    " + "".join(f"{n:>7}" for n in nhan))
    for pos in range(len(tok)):
        w = ghi[pos * m["n_head"] + h]
        assert abs(sum(w) - 1) < 1e-9
        print(f"{nhan[pos]:>6}   " + "".join(f"{x:7.3f}" for x in w))
