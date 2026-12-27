"""Phần dùng chung của chương 2: nạp mô hình đã huấn luyện và bản gpt chạy bằng số thực thường."""
import json, math, os, sys
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(D, "..", "chung"))
import microgpt_ham as mh
M = json.load(open(os.path.join(D, "..", "chung", os.environ.get("TRONG_SO", "trong_so.json"))))
CHU = M["uchars"]; BOS = len(CHU); TEN_TOK = CHU + ["hết"]


def mo_hinh(sd=None):
    return mh.nap(sd or M["state_dict"], M["n_layer"], M["n_embd"], M["n_head"])


def softmax(s, nhiet=1.0):
    mx = max(s); e = [math.exp((x - mx) / nhiet) for x in s]; t = sum(e)
    return [x / t for x in e]
