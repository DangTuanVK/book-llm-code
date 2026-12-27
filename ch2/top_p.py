"""Lấy mẫu top-p ở nhiệt độ 1: số token được giữ và tên sinh ra."""
import random
from chung2 import *
import gpt_so


def top_p(p, nguong):
    """Trả về {token: xác suất đã chia lại} của tập nhỏ nhất có tổng >= nguong."""
    giu, tong = [], 0.0
    for v in sorted(range(len(p)), key=lambda v: -p[v]):
        giu.append(v); tong += p[v]
        if tong >= nguong: break
    return {v: p[v] / tong for v in giu}


if __name__ == "__main__":
    co = {l.strip() for l in open(os.path.join(mh.GOC, "input.txt"))}
    for nguong in (1.0, 0.95, 0.9, 0.8, 0.5):
        r = random.Random(1); ds, sl = [], []
        for _ in range(3000):
            m = gpt_so.MoHinh(M["state_dict"], M["n_layer"], M["n_head"], M["block_size"]); t, o = BOS, ""
            for i in range(M["block_size"]):
                q = top_p(softmax(m.buoc(t, i)), nguong); sl.append(len(q))
                t = r.choices(list(q), weights=list(q.values()))[0]
                if t == BOS: break
                o += CHU[t]
            ds.append(o)
        print(f"p = {nguong}: giữ trung bình {sum(sl) / len(sl):.1f} token (ít nhất {min(sl)}, nhiều nhất {max(sl)}); khác nhau {len(set(ds))}/3000; có trong dữ liệu {sum(x in co for x in ds)}/3000; ví dụ {', '.join(ds[:5])}")
