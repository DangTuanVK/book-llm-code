"""Lấy các hàm suy luận của microgpt.py để gọi riêng.

microgpt.py huấn luyện ngay khi được import, nên mô-đun này chỉ trích lớp Value và bốn hàm
linear, softmax, rmsnorm, gpt từ cây cú pháp của tệp gốc. Mã không bị sửa; số dòng trong
ngăn xếp lời gọi trùng với số dòng của microgpt.py."""
import ast, math, os

GOC = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "code-llm", "microgpt"))
TEP = os.environ.get("MICROGPT", os.path.join(GOC, "microgpt.py"))
CAN = {"Value", "linear", "softmax", "rmsnorm", "gpt"}


def nap(state_dict=None, n_layer=1, n_embd=16, n_head=4):
    """Trả về không gian tên chứa Value, linear, softmax, rmsnorm, gpt và cấu hình đã cho."""
    cay = ast.parse(open(TEP, encoding="utf8").read(), TEP)
    cay.body = [n for n in cay.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in CAN]
    assert {n.name for n in cay.body} == CAN
    ns = {"math": math, "n_layer": n_layer, "n_embd": n_embd, "n_head": n_head, "head_dim": n_embd // n_head}
    exec(compile(cay, TEP, "exec"), ns)
    V = ns["Value"]
    ns["state_dict"] = {k: [[V(x) for x in hang] for hang in w] for k, w in (state_dict or {}).items()}
    return ns


def so(x):
    """Đổi Value (hoặc danh sách lồng nhau của Value) thành số thực."""
    return [so(i) for i in x] if isinstance(x, (list, tuple)) else getattr(x, "data", x)
