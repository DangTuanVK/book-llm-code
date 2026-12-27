"""Tokenizer BPE mức byte, đọc từ vựng và quy tắc ghép từ tệp GGUF. Không dùng thư viện ngoài."""
import struct, unicodedata

def doc_gguf(duong_dan):
    """Trả về (metadata, danh sách tensor, vị trí đầu vùng dữ liệu)."""
    f = open(duong_dan, "rb")
    d = lambda c: struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]
    xau = lambda: f.read(d("Q")).decode("utf-8")
    don = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def gia_tri(kieu):
        if kieu == 8: return xau()
        if kieu == 9:
            con, n = d("I"), d("Q")
            return [gia_tri(con) for _ in range(n)]
        return d(don[kieu])
    assert f.read(4) == b"GGUF" and d("I") == 3
    n_tensor, n_kv = d("Q"), d("Q")
    meta = {}
    for _ in range(n_kv):
        khoa = xau()
        meta[khoa] = gia_tri(d("I"))
    tensor = []
    for _ in range(n_tensor):
        ten = xau()
        chieu = [d("Q") for _ in range(d("I"))]
        tensor.append((ten, chieu, d("I"), d("Q")))   # tên, chiều, kiểu số, độ lệch
    can = meta.get("general.alignment", 32)
    return meta, tensor, (f.tell() + can - 1) // can * can

def bang_byte():
    """Gán cho mỗi giá trị byte một ký tự in được."""
    thang = [*range(33, 127), *range(161, 173), *range(174, 256)]
    bang = {b: chr(b) for b in thang}
    for b in range(256):
        if b not in bang: bang[b] = chr(256 + len(bang) - len(thang))
    return bang

BYTE = bang_byte()
NGUOC = {c: b for b, c in BYTE.items()}

def tach(s, dau_ket_hop=True):
    """Tách văn bản thành mảnh theo biểu thức chính quy của Qwen. dau_ket_hop: tính cả nhóm M là chữ."""
    nhom = [unicodedata.category(c)[0] for c in s]
    chu = [n == "L" or (dau_ket_hop and n == "M") for n in nhom]
    so = [n == "N" for n in nhom]
    trang = [c.isspace() for c in s]
    manh, i, n = [], 0, len(s)
    def chay(j, dk):
        while j < n and dk(j): j += 1
        return j
    while i < n:
        j = i
        if s[i] == "'":                                                 # 's, 't, 're, ...
            for duoi in ("s", "t", "re", "ve", "m", "ll", "d"):
                if s[i + 1:i + 1 + len(duoi)].lower() == duoi: j = i + 1 + len(duoi); break
        if j == i:                                                      # [^\r\n\p{L}\p{N}]?\p{L}+
            k = i if chu[i] or s[i] in "\r\n" or so[i] else i + 1
            if k < n and chu[k]: j = chay(k, lambda x: chu[x])
        if j == i and so[i]: j = i + 1                                  # \p{N}
        if j == i:                                                      #  ?[^\s\p{L}\p{N}]+[\r\n]*
            k = i + (s[i] == " ")
            m = chay(k, lambda x: not (trang[x] or chu[x] or so[x]))
            if m > k: j = chay(m, lambda x: s[x] in "\r\n")
        if j == i:                                                      # \s*[\r\n]+ | \s+(?!\S) | \s+
            j = chay(i, lambda x: trang[x])
            xuong = max((x for x in range(i, j) if s[x] in "\r\n"), default=-1)
            if xuong >= 0: j = xuong + 1
            elif j < n and j - i > 1: j -= 1
        manh.append(s[i:j]); i = j
    return manh

class Tokenizer:
    def __init__(self, duong_dan):
        self.meta = doc_gguf(duong_dan)[0]
        self.vocab = self.meta["tokenizer.ggml.tokens"]
        self.ma = {t: i for i, t in enumerate(self.vocab)}
        self.hang = {tuple(m.split(" ")): r for r, m in enumerate(self.meta["tokenizer.ggml.merges"])}
        self.nho = {}

    def ghep(self, manh, buoc=None):
        """Ghép các ký hiệu của một mảnh theo thứ hạng nhỏ nhất. buoc: danh sách ghi lại từng bước."""
        x = [BYTE[b] for b in manh.encode("utf-8")]
        while len(x) > 1:
            r, i = min((self.hang.get(c, 1 << 30), i) for i, c in enumerate(zip(x, x[1:])))
            if r == 1 << 30: break
            x[i:i + 2] = [x[i] + x[i + 1]]
            if buoc is not None: buoc.append((r, i, list(x)))
        return x

    def ma_hoa(self, s, dau_ket_hop=True):
        ra = []
        for m in tach(s, dau_ket_hop):
            if m not in self.nho: self.nho[m] = [self.ma[t] for t in self.ghep(m)]
            ra += self.nho[m]
        return ra

    def byte(self, i):
        return bytes(NGUOC[c] for c in self.vocab[i])

    def giai_ma(self, ids):
        return b"".join(self.byte(i) for i in ids).decode("utf-8", "replace")
