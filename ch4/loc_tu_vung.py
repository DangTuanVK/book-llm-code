"""Đếm token bị bộ lọc của dee loại, trước và sau bản vá, và phần văn bản tiếng Việt cần tới các token đó."""
import collections, sys, unicodedata
from bpe import Tokenizer
from ngu_lieu import doan
tk = Tokenizer(sys.argv[1]); en, vi, _ = doan()

def cho_qua(b, va=False):
    """Bản Python của is_latin_pl_code_token; va=True thêm hai nhánh tiếng Việt của bản vá."""
    if len(b) <= 1: return True
    i, n = 0, len(b)
    tiep = lambda k: k < n and b[k] & 0xC0 == 0x80
    while i < n:
        c = b[i]
        if c < 0x80: i += 1
        elif 0xC2 <= c <= 0xC5 and tiep(i + 1): i += 2
        elif c == 0xE2 and tiep(i + 2) and (b[i + 1] in (0x80, 0x81) or 0x86 <= b[i + 1] <= 0x89): i += 3
        elif va and c == 0xC6 and (i + 1 == n or b[i + 1] in (0xA0, 0xA1, 0xAF, 0xB0)): i += 2
        elif va and c == 0xE1 and (i + 1 == n or b[i + 1] in (0xBA, 0xBB) and (i + 2 == n or tiep(i + 2))): i += 3
        else: return False
    return True

def duoc_giu(va):
    ra = set()
    for i, t in enumerate(tk.vocab):
        if len(t) >= 2 and t[0] == "<" and t[-1] == ">": ra.add(i); continue
        try: b = tk.byte(i)
        except KeyError: b = t.encode()        # token giữ chỗ [PAD...] chỉ gồm ký tự ASCII
        if cho_qua(b, va): ra.add(i)
    return ra
goc, moi = duoc_giu(False), duoc_giu(True)
for ten, s in (("gốc", goc), ("đã vá", moi)):
    print(f"bộ lọc {ten:6}: giữ {len(s):7} / {len(tk.vocab)} token, ma trận 1 bit {len(s) * 272 / 2**20:.1f} MiB")   # mỗi hàng: 2.048 bit và 8 hệ số FP16
print("thêm nhờ bản vá:", len(moi - goc), [tk.byte(i).decode("utf-8", "backslashreplace") for i in sorted(moi - goc)[:200:16]])
for ten, d in (("Anh", en), ("Việt", vi)):
    ids = [i for s in d for i in tk.ma_hoa(s)]; tu = [tk.ma_hoa(" " + w) for s in d for w in s.split()]
    for tb, s in (("gốc", goc), ("đã vá", moi)):
        mat = [i for i in ids if i not in s]; c = collections.Counter(mat)
        print(f"{ten:5} {tb:6}: token bị loại {len(mat):6} / {len(ids)} = {100 * len(mat) / len(ids):5.1f}%, từ có token bị loại {100 * sum(any(i not in s for i in w) for w in tu) / len(tu):5.1f}%",
              [tk.byte(i).decode("utf-8", "replace").strip() for i, _ in c.most_common(8)])
bang = collections.defaultdict(list)
for c in "aăâbcdđeêghiklmnoôơpqrstuưvxy":
    for dau in ("", "\u0300", "\u0301", "\u0309", "\u0303", "\u0323"):
        x = unicodedata.normalize("NFC", c + dau)
        if len(x) == 1 and (not dau or c in "aăâeêioôơuưy"): bang[cho_qua(x.encode())].append(x)
print("chữ thường bị loại:", len(bang[False]), "".join(bang[False])); print("chữ thường được giữ:", len(bang[True]), "".join(bang[True]))
