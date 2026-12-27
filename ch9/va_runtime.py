"""Tạo bản sao có điểm móc của hai tệp engine: vòng MoE, hàng Engram và cổng alpha. Dùng: va_runtime.py THƯ_MỤC_SRC THƯ_MỤC_ĐÍCH
Kho mã gốc không bị sửa; bản sao được nạp trước nhờ thứ tự -I (xem bien_dich.sh)."""
import sys
N, R = sys.argv[1:3]
def thay(t, cu, moi):
    assert t.count(cu) == 1, (t.count(cu), cu); return t.replace(cu, moi)
s = open(N + "/qwen4_moe_runtime.hpp", encoding="utf8").read(); a = s.index("Qwen4StepStats forward_token("); b = s.index("int32_t argmax_logits_ptr", a); t = s[a:b]
t = thay(t, "const float sh_gate = q4_sigmoid(sh_dot);", "float sh_gate = q4_sigmoid(sh_dot); if (khi_moe) khi_moe(LanMoe{l, pos, mixed_x.data(), rlog, rsum, top_e, top_w, &sh_gate});")
t = thay(t, "for (int i = 0; i < D_MODEL; ++i) moe_acc[i] = sh_gate * sh_out[i];", "for (int i = 0; i < D_MODEL; ++i) moe_acc[i] = sh_gate * sh_out[i];\n                if (khi_chung) khi_chung(l, moe_acc.data());")
t = thay(t, "qwen4_hc_combine(res_hc.data(), moe_acc.data(), ffn_inject, D_MODEL, HC_MULT);", "if (khi_ra) khi_ra(l, moe_acc.data());\n            qwen4_hc_combine(res_hc.data(), moe_acc.data(), ffn_inject, D_MODEL, HC_MULT);")
t = thay(t, "engram_io.submit_async(ple_rows);", "if (khi_hang) khi_hang(ple_rows);\n            engram_io.submit_async(ple_rows);")
t = thay(t, "engram_io.wait_and_dequant(ple_emb.data());", "engram_io.wait_and_dequant(ple_emb.data()); if (khi_nhung) khi_nhung(ple_emb.data(), res_hc.data());")
t = thay(t, "st.engram_alpha_cnt += 1;", "st.engram_alpha_cnt += 1; if (khi_chen_xong) khi_chen_xong(res_hc.data());")
s = s[:a] + t + s[b:]; i = s.index("struct Qwen4MoeRuntime"); i = s.rindex("\n", 0, i) + 1
s = s[:i] + """struct LanMoe { int l, pos; const float *x, *e; float tong; int *chon; float *w; float *chung; };   // e / tong: softmax trên 256 chuyên gia
inline std::function<void(const LanMoe &)> khi_moe;             // được sửa danh sách, trọng số và cổng của chuyên gia dùng chung
inline std::function<void(int, const float *)> khi_chung, khi_ra;   // phần của chuyên gia dùng chung; tổng của cả khối
inline std::function<void(int32_t *)> khi_hang;                 // 16 hàng Engram trước khi đọc
inline std::function<void(float *, const float *)> khi_nhung;   // 2.048 số vừa đọc, bốn nhánh trước khi chèn
inline std::function<void(const float *)> khi_chen_xong;
""" + s[i:]
open(R + "/qwen4_moe_runtime.hpp", "w", encoding="utf8").write("#include <functional>\n" + s)
k = open(N + "/qwen4_kernels.hpp", encoding="utf8").read(); a = k.index("inline void qwen4_ple_forward_token("); b = k.index("apply_engram_gated_pruning(", a); t = k[a:b]
t = thay(t, "const float g = q4_sigmoid(sgn * mag);", "float g = q4_sigmoid(sgn * mag); if (khi_alpha) khi_alpha(c, s, g);")
k = k[:a] + "inline std::function<void(int, float, float &)> khi_alpha;   // nhánh, tích vô hướng, cổng\n" + t + k[b:]
open(R + "/qwen4_kernels.hpp", "w", encoding="utf8").write("#include <functional>\n" + k)
