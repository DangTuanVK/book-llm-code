# Ghi mọi lời gọi tới các hàm chính trong một lần gọi forward_token (token sinh đầu tiên). Chạy bằng lan_theo.sh.
set pagination off
set confirm off
set breakpoint pending on
python
import gdb, collections
HAM = ["gemv_ggml_avx2", "gemv_q8_0_fp32_exact", "qwen4_hc_mix", "qwen4_hc_combine", "qwen4_ple_hash_rows", "qwen4_ple_forward_token",
       "forward_q8_0_1bit_sieve", "sample_primary", "qwen4_qsa_select_tokens_f16"]
nk = []; bat = [False]
def thuong():  # vùng OpenMP được trình biên dịch tách thành hàm riêng, tên có _omp_fn; bỏ qua
    return "_omp_fn" not in (gdb.selected_frame().name() or "")
class B(gdb.Breakpoint):
    def __init__(s, ten): super().__init__(ten); s.ten = ten
    def stop(s):
        if bat[0] and thuong():
            f = gdb.selected_frame(); g = f.older(); sal = g.find_sal() if g else None
            def doc(n):
                try: return int(f.read_var(n))
                except Exception: return None
            nk.append((s.ten, (g.name() or "?").split("::")[-1].split("(")[0] if g else "?", sal.line if sal else 0, doc("M"), doc("K")))
        return False
class F(gdb.Breakpoint):
    dem = 0
    def stop(s):
        if not thuong(): return False
        F.dem += 1
        if bat[0]: return True
        sinh = gdb.selected_frame().older().find_sal().line > 1200
        if F.dem == 1 or sinh: gdb.execute("bt 6")
        bat[0] = sinh
        return False
F("n100::Qwen4MoeRuntime::forward_token")
for h in HAM: B(h)
gdb.execute("run")
print("== TỔNG", len(nk)); 
for k, c in collections.Counter(nk).items(): print(c, *k)
print("== THỨ TỰ, bỏ lặp liền nhau"); t = None; d = 0
for x in nk + [None]:
    if x == t: d += 1
    else:
        if t: print(d, *t)
        t, d = x, 1
end
kill
quit
