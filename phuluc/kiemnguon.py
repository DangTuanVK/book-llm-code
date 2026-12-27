#!/usr/bin/env python3
"""Kiểm mã trích và giả mã của sách với các kho ở code-llm/.

  python3 code/phuluc/kiemnguon.py

- Khối minted có dòng \\nguonma{kho}{tệp}{dòng} ngay sau phải đúng nguyên văn và liên tiếp kể từ dòng
  đó. Được phép: ngắt dòng và thụt lề khác, chú thích khác, dòng `# ...` hoặc `// ...` ở chỗ lược.
- Mã của chính sách: đặt dòng này trong chú thích, %\\nguonma{sach}{tệp trong code/}{dòng}, để không in ra.
- \\nguonalg và \\nguondn: dòng ghi trong sách phải bắt đầu bằng (hoặc chứa) dấu hiệu đã nêu.
- \\malk: dòng phải tồn tại. Mã thoát 1 nếu có lỗi."""
import glob, re, sys

KHO = {"mg": "code-llm/microgpt/", "dee": "code-llm/dynamic-engram-engine/", "lc": "code-llm/llama.cpp/", "tf": "code-llm/transformers/", "sach": "code/"}
doc = lambda k, t: open(KHO[k] + t, encoding="utf-8").read().split("\n")


def gon(dong, py):
    ra, nhay = "", ""
    for i, c in enumerate(dong):
        if nhay:
            nhay = "" if c == nhay else nhay
        elif c in "\"'":
            nhay = c
        elif c == "#" and py or dong.startswith("//", i) and not py:
            break
        ra += "" if c.isspace() and not nhay else c
    return ra


loi = khoi = alg = 0
KH = re.compile(r"\\begin\{minted\}(?:\[[^\]]*\])?\{(\w+)\}\n(.*?)\\end\{minted\}\n(%?\\nguonma\{(\w+)\}\{([^}]*)\}\{(\d+)\})?", re.S)
for tep in sorted(glob.glob("chapters/ch*/main.tex")):
    s = open(tep, encoding="utf-8").read()
    for m in KH.finditer(s):
        if not m[3]:
            if m[1] in ("python", "cpp", "c"):
                print(f"{tep}: khối {m[1]} không có nguồn: {m[2].strip().splitlines()[0][:60]}")
                loi += 1
            continue
        khoi += 1
        py = m[5].endswith(".py")
        con = "".join(gon(l, py) for l in doc(m[4], m[5])[int(m[6]) - 1:])
        for i, doan in enumerate(re.split(r"^\s*(?:#|//) \.\.\.\s*$", m[2], flags=re.M)):
            d = "".join(gon(l, py) for l in doan.split("\n"))
            vt = con.find(d)
            if vt < 0 or i == 0 and vt > 0:
                print(f"{tep}: khối ở {m[5]}:{m[6]} lệch nguồn, đoạn {i}: {d[:80]}")
                loi += 1
                break
            con = con[vt + len(d):]
    for m in re.finditer(r"\\(?:nguonalg|nguondn)\{(\w+)\}\{([^}]*)\}\{([^}]*)\}\{(\d+)\}", s):
        alg += 1
        if m[3].replace("\\_", "_") not in doc(m[1], m[2])[int(m[4]) - 1]:
            print(f"{tep}: {m[2]}:{m[4]} không chứa {m[3]}")
            loi += 1
    for m in re.finditer(r"\\malk\{(\w+)\}\{([^}]*)\}\{(\d+)\}", s):
        if int(m[3]) > len(doc(m[1], m[2])):
            print(f"{tep}: {m[0]} quá cuối tệp")
            loi += 1
print(f"{khoi} khối trích, {alg} giả mã hoặc định nghĩa, {loi} lỗi")
sys.exit(loi > 0)
