"""So bản Python với dee và llama.cpp trên cùng ngữ liệu, rồi đếm token. Dùng: doi_chieu.py THƯ_MỤC_CHƯƠNG_TRÌNH TỆP_1.gguf [TỆP_2]"""
import subprocess, sys
from bpe import Tokenizer, tach
from ngu_lieu import doan
bin_ = sys.argv[1]; TEP = sys.argv[2:]; tk = Tokenizer(TEP[0])
def ngoai(ct, dong):
    r = subprocess.run([f"{bin_}/{ct}", *TEP], input="\n".join(dong) + "\n", capture_output=True, text=True, check=True)
    return [[int(x) for x in l.split()] for l in r.stdout.split("\n")[:-1]]
en, vi, nfd = doan()
KHO = ["Don't stop, we'LL go.", "x  =  3.14;\t// pi", "a   b    ", "Giá 1.250.000đ (giảm 20%)", "Đường Nguyễn Huệ, Q.1", "日本語 и русский", "số ½ và x²", "“trích dẫn” – gạch…", "🙂 vui", "\u00a0cách cứng", "ก็ไทย", "हिन्दी"]
print(f"{'ngữ liệu':14}{'đoạn':>6}{'token py':>10}{'token dee':>10}{'token lc':>10}{'py = lc':>9}{'py = dee':>9}")
kq = {}
for ten, dong in (("Anh", en), ("Việt NFC", vi), ("Việt NFD", nfd), ("câu khó", KHO)):
    p = [tk.ma_hoa(s) for s in dong]; a = ngoai("ma_dee", dong); b = ngoai("ma_lc", dong); kq[ten] = p, a, b
    assert [tk.giai_ma(x) for x in p] == dong          # mã hóa rồi giải mã phải trả lại nguyên văn
    print(f"{ten:14}{len(dong):6}{sum(map(len, p)):10}{sum(map(len, a)):10}{sum(map(len, b)):10}"
          f"{sum(x == y for x, y in zip(p, b)):9}{sum(x == y for x, y in zip(p, a)):9}")
q2 = [tk.ma_hoa(s, dau_ket_hop=False) for s in nfd]
print("NFD, quy tắc cũ không có nhóm M: bản Python trùng dee ở", sum(x == y for x, y in zip(q2, kq["Việt NFD"][1])), "đoạn")
hien = lambda ids: "|".join(tk.byte(i).decode("utf-8", "backslashreplace") for i in ids)
print("\nCâu khó có kết quả khác nhau:")
for s, p, a, b in zip(KHO, *kq["câu khó"]):
    if not p == a == b: print(repr(s), "\n  py ", hien(p), "\n  dee", hien(a), "\n  lc ", hien(b))
# Token nào của từ vựng không tự tạo lại được bằng các quy tắc ghép?
kieu = tk.meta["tokenizer.ggml.token_type"]
import collections
print("\nloại token:", dict(collections.Counter(kieu)))
khong = []; hong = 0
for i, t in enumerate(tk.vocab):
    if kieu[i] != 1: continue
    try: s = tk.byte(i).decode("utf-8")
    except UnicodeDecodeError: hong += 1; continue
    if tach(s) == [s] and [tk.ma[x] for x in tk.ghep(s)] != [i]: khong.append(s)
print("token thường không phải UTF-8 trọn vẹn:", hong, "| là một mảnh nhưng ghép không ra chính nó:", len(khong), khong[:8])
