#!/usr/bin/env python3
"""Sinh bảng tra từ mã nguồn về sách cho phụ lục B: mỗi khối mã trích có \\nguonma trong một listing thành một hàng.

  python3 code/phuluc/bang_tra.py > chapters/cmdref/bang_tra.tex

Chạy lại sau khi thêm hoặc sửa mã trích ở bất kỳ chương nào."""
import glob, os, re
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TEN = {"mg": r"\texttt{microgpt.py}", "dee": r"\texttt{dynamic-\allowbreak engram-\allowbreak engine}", "lc": r"\texttt{llama.cpp}", "tf": r"\texttt{transformers}"}
hang = []
for t in glob.glob("chapters/ch*/main.tex"):
    if not re.fullmatch(r"chapters/ch\d+/main\.tex", t): continue
    s = open(t, encoding="utf-8").read()
    for k in re.findall(r"\\begin\{listing\}.*?\\end\{listing\}", s, re.S):
        n = re.search(r"\\label\{(lst:[^}]+)\}", k); c = re.search(r"\\caption\{(.*)\}\s*\n\\label", k, re.S)
        for kho, tep, dong in re.findall(r"^\\nguonma(?:tiep)?\{(\w+)\}\{([^}]+)\}\{(\d+)\}", k, re.M):
            if kho in TEN and n and c: hang.append((list(TEN).index(kho), tep, int(dong), kho, n[1], " ".join(c[1].split())))
hang.sort()
print("% Sinh tự động bằng code/phuluc/bang_tra.py; không sửa tay.")
print(r"""\begingroup\footnotesize
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{6.9cm}>{\raggedright\arraybackslash}p{6.9cm}r@{}}
\caption{Vị trí của các đoạn mã được trích trong sách, xếp theo kho, tệp và dòng.}
\label{tab:cmdref-tra}\\
\toprule \textbf{Tệp và dòng} & \textbf{Nội dung} & \textbf{Mã số} \\ \midrule \endfirsthead
\toprule \textbf{Tệp và dòng} & \textbf{Nội dung} & \textbf{Mã số} \\ \midrule \endhead
\bottomrule \endfoot""")
cu = None
for _, tep, dong, kho, nhan, cap in hang:
    if kho != cu:
        if cu: print(r"\addlinespace")
        print(rf"\multicolumn{{3}}{{@{{}}l}}{{{TEN[kho]}}} \\*"); cu = kho
    hien = tep.replace("src/transformers/models/", "").replace("_", r"\_\allowbreak{}").replace("/", r"/\allowbreak{}")
    print(rf"\malk{{{kho}}}{{{tep}}}{{{dong}}}{{\texttt{{{hien}:{dong}}}}} & {cap.rstrip('.')} & \ref{{{nhan}}} \\")
print(r"\end{longtable}" + "\n" + r"\endgroup")
