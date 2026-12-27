"""Bốn văn bản dài từ Belebele: mỗi dòng "nhãn<TAB>đoạn A<TAB>phần đệm<TAB>phần mới". Dùng: tao_van_ban.py THƯ_MỤC_BELEBELE > dai.tsv"""
import json, random, sys
for i, l in enumerate(("en", "vi", "en", "vi")):
    P = list(dict.fromkeys(" ".join(json.loads(x)["flores_passage"].split()) for x in open(f"{sys.argv[1]}/bel_{l}.jsonl", encoding="utf8")))
    random.Random(i).shuffle(P); print(l + str(i // 2 + 1), " ".join(P[:3]), " ".join(P[8:140]), " ".join(P[140:150]), sep="\t")
