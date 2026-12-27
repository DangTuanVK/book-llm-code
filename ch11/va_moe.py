"""Tạo thư mục chứa các tệp đầu của engine, trong đó khối MoE có thêm cách "một vùng, hai pha". Dùng: va_moe.py NGUỒN ĐÍCH
Kho mã gốc không bị sửa. Biến môi trường MOE_HAI_PHA=1 bật cách mới."""
import os, pathlib, sys
S, D = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True)
for h in S.glob("*.h*"):
    p = D / h.name; p.unlink(missing_ok=True)
    if h.name != "qwen4_moe_runtime.hpp": os.symlink(h, p)
p = D / "moe_hai_pha.hpp"; p.unlink(missing_ok=True); os.symlink(pathlib.Path(__file__).resolve().parent / "moe_hai_pha.hpp", p)
s = (S / "qwen4_moe_runtime.hpp").read_text(encoding="utf8"); a = s.index("Qwen4StepStats forward_token("); b = s.index("int32_t argmax_logits_ptr", a); t = s[a:b]
i = t.index("                gemv_ggml_avx2(L.sh_g, L.t_sh_g, mixed_x.data(), sh_g_out.data()"); j = t.index("                st.moe_cpu_ms += (now_ms() - tm0);", i)
t = t[:i] + """                if (moe_kieu && !calib_max) {
                    moi::ViecMoe v[TOP_K + 1]; v[0] = {L.sh_g, L.sh_u, L.sh_d, L.t_sh_g, L.t_sh_u, L.t_sh_d, sh_gate};
                    for (int k = 0; k < TOP_K; ++k) { const std::size_t e = static_cast<std::size_t>(top_e[k]); v[k + 1] = {L.exps_g + e * L.exp_g_stride, L.exps_u + e * L.exp_u_stride, L.exps_d + e * L.exp_d_stride, L.t_exps_g, L.t_exps_u, L.t_exps_d, top_w[k]}; }
                    moi::moe_hai_pha(v, TOP_K + 1, mixed_x.data(), moe_acc.data(), D_MODEL, MOE_INTER, num_threads, q4_silu);
                } else {
""" + t[i:j] + "                }\n" + t[j:]
s = s[:a] + t + s[b:]; i = s.index("struct Qwen4MoeRuntime"); i = s.rindex("\n", 0, i) + 1
s = s[:i] + 'inline int moe_kieu = [] { const char *e = std::getenv("MOE_HAI_PHA"); return e ? std::atoi(e) : 0; }();\n' + s[i:]
k = s.index("#include \"kernel_gguf_qk.hpp\"") if '#include "kernel_gguf_qk.hpp"' in s else s.index("#include"); s = s[:k] + '#include "moe_hai_pha.hpp"\n#include <cstdlib>\n' + s[k:]
(D / "qwen4_moe_runtime.hpp").write_text(s, encoding="utf8")
