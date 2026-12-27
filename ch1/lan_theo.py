"""In thứ tự các lời gọi hàm bên trong gpt() khi đọc token thứ ba của ví dụ ba token."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ba_token import SD, nap

ns = nap({**SD, "layer0.mlp_fc1": [[0] * 4] * 16, "layer0.mlp_fc2": [[0] * 16] * 4, "lm_head": [[0] * 4] * 3}, n_embd=4, n_head=2)
keys, values, ghi = [[]], [[]], []


def theo_doi(khung, su_kien, _):
    ten = khung.f_code.co_name
    if su_kien == "call" and ten in ("gpt", "linear", "softmax", "rmsnorm"):
        a = khung.f_locals
        kt = {"linear": lambda: f"W {len(a['w'])}x{len(a['w'][0])}, x dài {len(a['x'])}", "softmax": lambda: f"{len(a['logits'])} điểm",
              "rmsnorm": lambda: f"x dài {len(a['x'])}", "gpt": lambda: f"token_id={a['token_id']}, pos_id={a['pos_id']}"}[ten]()
        ghi.append((khung.f_back.f_code.co_name, khung.f_back.f_lineno, ten, khung.f_code.co_firstlineno, kt))


for pos in range(3):
    ghi.clear()
    sys.setprofile(theo_doi)
    ns["gpt"](pos, pos, keys, values)
    sys.setprofile(None)
for goi, dong, ten, dau, kt in ghi:
    print(f"{goi.strip('<>')}:{dong if goi == 'gpt' else '-'} -> {ten} (khai báo dòng {dau}): {kt}")
print("KV cache của tầng 0:", len(keys[0]), "key,", len(values[0]), "value")
