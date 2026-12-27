"""Ba phép kiểm bổ sung: ignore_merges, mảnh rất dài, và tokenizer của Gemma 4."""
import subprocess, sys, time
from bpe import Tokenizer, tach
from ngu_lieu import doan
B, GEMMA, *TEP = sys.argv[1:]; tk = Tokenizer(TEP[0]); kieu = tk.meta["tokenizer.ggml.token_type"]
def goi(ct, tep, dong):
    r = subprocess.run([f"{B}/{ct}", *tep], input="\n".join(dong) + "\n", capture_output=True, text=True, check=True)
    return [[int(x) for x in l.split()] for l in r.stdout.split("\n")[:-1]], r.stderr
ds = []
for i, t in enumerate(tk.vocab):
    if kieu[i] != 1: continue
    try: s = tk.byte(i).decode("utf-8")
    except UnicodeDecodeError: continue
    if "\n" not in s and tach(s) == [s] and [tk.ma[x] for x in tk.ghep(s)] != [i]: ds.append((i, s))
a, b = goi("ma_dee", TEP[:1], [s for _, s in ds])[0], goi("ma_lc", TEP, [s for _, s in ds])[0]
print(f"{len(ds)} mảnh có token riêng mà ghép không tới: llama.cpp cho đúng 1 token ở {sum(x == [i] for (i, _), x in zip(ds, b))}, dee ở {sum(x == [i] for (i, _), x in zip(ds, a))}")
print("  chữ Latinh trong số này:", [s for _, s in ds if any("a" <= c.lower() <= "z" for c in s)][:20])
for n in (1000, 2000, 4000, 8000):
    s = ("ngoằnngoèo" * n)[:n]; x, e = goi("ma_dee", TEP[:1], [s]); y, e2 = goi("ma_lc", TEP, [s])
    print(f"mảnh dài {n} ký tự ({len(s.encode())} byte), {len(x[0])} token, trùng nhau {x == y}: dee {e.splitlines()[0].split(', ')[2]}, llama.cpp {e2.strip()}")
en, vi, nfd = doan(); x, e = goi("ma_dee", TEP[:1], vi); y, e2 = goi("ma_lc", TEP, vi)
print("488 đoạn tiếng Việt:\n  dee " + "\n  dee ".join(e.splitlines()) + "\n  llama.cpp " + e2.strip())
g = [sum(map(len, goi("ma_lc", [GEMMA], d)[0])) for d in (en, vi, nfd)]; print("Gemma 4: token Anh, Việt NFC, Việt NFD =", g, "tỉ số Việt/Anh", round(g[1] / g[0], 3), "NFD/NFC", round(g[2] / g[1], 3))
