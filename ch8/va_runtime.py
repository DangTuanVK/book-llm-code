"""Tạo bản sao của qwen4_moe_runtime.hpp có một điểm móc trước vòng tính attention của QSA. Dùng: va_runtime.py NGUỒN ĐÍCH
Kho mã gốc không bị sửa; bản sao được nạp trước nhờ thứ tự -I (xem bien_dich.sh)."""
import sys
s = open(sys.argv[1], encoding="utf8").read(); a = s.index("---- Qwen Sparse Attention", s.index("forward_token(")); b = s.index("lap(&st.dense_qsa_ms);", a); t = s[a:b]
def thay(t, cu, moi):
    assert t.count(cu) == 1, (t.count(cu), cu); return t.replace(cu, moi)
t = thay(t, "const bool use_sparse = !sel_pos.empty();",
         "const bool xong = khi_qsa && khi_qsa(LanQsa{l, gqi, pos, mixed_x.data(), q_cur, g_cur, k_buf.data(), v_buf.data(), &sel_pos, attn_out.data()});\n                const bool use_sparse = !sel_pos.empty();")
t = thay(t, "gemv_ggml_avx2(L.idx_k_proj_ram.data()", "const double tk0 = now_ms();\n                    gemv_ggml_avx2(L.idx_k_proj_ram.data()")      # ba mốc thời gian của bộ chỉ mục
t = thay(t, "if ((pos + 1) % QSA_KPOOL == 0) {", "gio_qsa[0] += now_ms() - tk0;\n                    if ((pos + 1) % QSA_KPOOL == 0) {")
t = thay(t, "alignas(32) float qi[QSA_IDX_H * QSA_IDX_DIM];", "alignas(32) float qi[QSA_IDX_H * QSA_IDX_DIM]; const double tq0 = now_ms();")
t = thay(t, "for (int h = 0; h < QSA_IDX_H; ++h) q4_rms_norm_vec(qi", "gio_qsa[1] += now_ms() - tq0; const double tc0 = now_ms();\n                        for (int h = 0; h < QSA_IDX_H; ++h) q4_rms_norm_vec(qi")
t = thay(t, "QSA_IDX_H, QSA_IDX_DIM, sel_pos);", "QSA_IDX_H, QSA_IDX_DIM, sel_pos); gio_qsa[2] += now_ms() - tc0;")
t = thay(t, "const int kvh = h / 8;", "const int kvh = h / 8; if (xong) continue;")
s = s[:a] + t + s[b:]; i = s.index("struct Qwen4MoeRuntime"); i = s.rindex("\n", 0, i) + 1
s = s[:i] + """struct LanQsa { int l, gqi, pos; const float *x, *q; float *g; const float *k, *v; std::vector<int> *chon; float *o; };
inline double gio_qsa[3];                             // ms: chiếu khóa thô, chiếu Query phụ, chấm điểm và chọn
inline std::function<bool(const LanQsa &)> khi_qsa;    // được sửa danh sách chọn và cổng; trả về true: đã tự tính o
""" + s[i:]
open(sys.argv[2], "w", encoding="utf8").write("#include <functional>\n" + s)
