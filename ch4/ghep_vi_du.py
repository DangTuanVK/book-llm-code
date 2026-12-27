"""In từng bước ghép của vài từ."""
import sys, unicodedata
from bpe import Tokenizer
tk = Tokenizer(sys.argv[1])
for w in sys.argv[2:]:
    for d in dict.fromkeys((unicodedata.normalize("NFC", w), unicodedata.normalize("NFD", w))):
        b = d.encode(); buoc = []; kq = tk.ghep(d, buoc)
        print(f"\n{d!r}: {len(d)} ký tự, {len(b)} byte: {b.hex(' ').upper()}")
        from bpe import BYTE
        print("   bắt đầu        ", " | ".join(BYTE[x] for x in b))
        for r, i, x in buoc: print(f"   hạng {r:6} tại {i}", " | ".join(x))
        print("   mã:", [tk.ma[t] for t in kq], [tk.byte(tk.ma[t]) for t in kq])
