"""Tạo thư mục tệp đầu của engine trong đó mọi phép nhân của nhánh --native đi qua nen::nhan. Dùng: va_nen.py NGUỒN ĐÍCH. Kho gốc không bị sửa."""
import os, pathlib, re, sys
S, D = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True)
for h in S.glob("*.h*"):
    p = D / h.name; p.unlink(missing_ok=True)
    if h.name != "qwen4_moe_runtime.hpp": os.symlink(h, p)
p = D / "nen.hpp"; p.unlink(missing_ok=True); os.symlink(pathlib.Path(__file__).resolve().parent / "nen.hpp", p)
s = (S / "qwen4_moe_runtime.hpp").read_text(encoding="utf8"); a = s.index("Qwen4StepStats forward_token("); b = s.index("int32_t argmax_logits_ptr", a); t = s[a:b]
LOP = {"L.attn_qkv_gate": "VAO", "L.attn_q": "VAO", "L.attn_k": "VAO", "L.attn_v": "VAO", "L.ssm_out": "RA", "L.attn_o": "RA", "L.sh_g": "CHUNG_GU", "L.sh_u": "CHUNG_GU", "L.sh_d": "CHUNG_D", "L.exps_g": "CG_GU", "L.exps_u": "CG_GU", "L.exps_d": "CG_D"}
dem = 0
def thay(m):
    global dem; dem += 1; return f"nen::nhan(nen::{LOP[m[1]]}, l, {m[1]}"
t = re.sub(r"gemv_ggml_avx2\((L\.(?:attn_qkv_gate|attn_[qkvo]|ssm_out|sh_[gud]|exps_[gud]))\b(?=[, ])", thay, t); assert dem == 12, dem
c = "if (mode == Qwen4RunMode::NATIVE_GGUF) {\n                qwen4_hc_mix("; assert t.count(c) == 2; t = t.replace(c, "if (mode == Qwen4RunMode::NATIVE_GGUF && !(nen::bat && nen::ch.hc4)) {\n                qwen4_hc_mix(")
s = s[:a] + t + s[b:]; k = s.index("#include"); s = s[:k] + '#include "nen.hpp"\n' + s[k:]; (D / "qwen4_moe_runtime.hpp").write_text(s, encoding="utf8")
