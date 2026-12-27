"""Tỉ lệ chuyên gia phải đọc từ SSD khi RAM chỉ giữ C chuyên gia mỗi tầng (thay thế theo LRU), trên dấu vết thật của chương 9.
Dùng: cache_chuyen_gia.py TỆP_MOE...   (bản ghi 80 byte: tám số hiệu 16 bit ở đầu, 40 bản ghi mỗi token)"""
import collections, struct, sys
MB, GBS = 20149 / 10240, 0.545   # dung lượng trung bình của một chuyên gia; tốc độ đọc khối 2 MB đo bằng doc_dia
v = []
for t in sys.argv[1:]:
    d = open(t, "rb").read(); v += [[struct.unpack_from("<8H", d, (i * 40 + l) * 80) for l in range(40)] for i in range(len(d) // 3200)]
print(f"{len(v)} token, bỏ {len(v) // 4} token đầu khi tính trung bình")
for C in 32, 64, 96, 128, 160, 192, 224:
    hut = n = 0
    for l in range(40):
        q = collections.OrderedDict()
        for i, tk in enumerate(v):
            for e in tk[l]:
                if e in q: q.move_to_end(e)
                else:
                    q[e] = 1; hut += i >= len(v) // 4
                    if len(q) > C: q.popitem(last=False)
            n += i >= len(v) // 4
    k = hut / n * 40; print(f"{C:3d} chuyên gia mỗi tầng | {C * 40 * MB / 1000:5.1f} GB | trượt {k / 320 * 100:5.1f}% | {k:6.1f} lần đọc mỗi token | {k * MB:6.1f} MB | chờ SSD {k * MB / GBS:6.1f} ms")
