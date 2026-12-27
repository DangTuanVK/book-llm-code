"""Tách Belebele tiếng Việt thành kho đoạn văn và câu hỏi. Dùng: tach_de.py bel.jsonl THƯ_MỤC_RA   (dữ liệu của bên thứ ba, không kèm trong kho)"""
import json, sys
R = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]; g = lambda s: " ".join(s.split()); doan, vt = [], {}
for r in R:
    p = g(r["flores_passage"])
    if p not in vt: vt[p] = len(doan); doan.append(p)
open(sys.argv[2] + "/doan.txt", "w", encoding="utf-8").write("".join(p + "\n" for p in doan))
open(sys.argv[2] + "/hoi.tsv", "w", encoding="utf-8").write("".join(f"{vt[g(r['flores_passage'])]}\t{g(r['question'])}\t" + "\t".join(g(r[f"mc_answer{k}"]) for k in (1, 2, 3, 4)) + f"\t{r['correct_answer_num']}\n" for r in R))
print(len(doan), "đoạn,", len(R), "câu")
