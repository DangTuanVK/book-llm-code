"""Ngữ liệu song song Anh -- Việt: các đoạn văn khác nhau của Belebele, cùng thứ tự ở hai ngôn ngữ."""
import json, os, unicodedata
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "du-lieu")
doc = lambda t: [json.loads(l) for l in open(f"{D}/bel_{t}.jsonl", encoding="utf-8")]
khoa = lambda r: (r["link"], r["question_number"])
def doan():
    en = {khoa(r): r["flores_passage"] for r in doc("en")}
    cap = {en[khoa(r)]: r["flores_passage"] for r in doc("vi")}    # bỏ đoạn lặp lại
    phang = lambda s: " ".join(s.split())
    A = [phang(a) for a in cap]
    V = [unicodedata.normalize("NFC", phang(v)) for v in cap.values()]
    return A, V, [unicodedata.normalize("NFD", v) for v in V]
