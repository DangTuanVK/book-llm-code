"""Tạo bản sao của qwen4_moe_runtime.hpp có hai điểm móc trong forward_token. Dùng: va_runtime.py NGUỒN ĐÍCH
Kho mã gốc không bị sửa; bản sao được nạp trước nhờ thứ tự -I (xem bien_dich.sh)."""
import sys
s = open(sys.argv[1], encoding="utf8").read(); a = s.index("forward_token("); b = s.index("---- Qwen Sparse Attention", a); t = s[a:b]
def chen(t, neo, moi):
    assert t.count(neo) == 1, (t.count(neo), neo); return t.replace(neo, neo + moi)
t = chen(t, "float *cs2 = cs0 + 16384;", "\n                if (khi_conv) khi_conv(dli, cs0);")
t = chen(t, "uint16_t *S_layer = dn_state.data() + static_cast<std::size_t>(dli) * DN_V_HEADS * 16384ULL;",
         "\n                if (khi_dn && khi_dn(LanDn{l, dli, mixed_x.data(), Q_base, K_base, V_base, z_buf.data(), ba_raw, L.ssm_a.data(), L.ssm_dt_bias.data(), L.ssm_norm.data(), S_layer, dn_out.data(), rms_eps})) {} else")
s = s[:a] + t + s[b:]; i = s.index("struct Qwen4MoeRuntime"); i = s.rindex("\n", 0, i) + 1
s = s[:i] + """struct LanDn { int l, dli; const float *x, *Q, *K, *V, *z, *ba, *a, *dt, *norm; uint16_t *S; float *o; float eps; };
inline std::function<bool(const LanDn &)> khi_dn;      // trả về true: đã tự tính o, bỏ qua vòng lặp của engine
inline std::function<void(int, float *)> khi_conv;     // trước phép tích chập của một tầng
""" + s[i:]
open(sys.argv[2], "w", encoding="utf8").write("#include <functional>\n" + s)
