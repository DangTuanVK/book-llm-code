# In beta và lambda (rho trong sách) của hai đầu Value 0 và 16 ở tầng 0, qua sáu token đầu. Chạy bằng lan_theo.sh.
set pagination off
set confirm off
set breakpoint pending on
python
import gdb
so = lambda t: f"{float(gdb.parse_and_eval(t)):.5g}"
class Dau(gdb.Breakpoint):
    n = 0       # số lần gặp đầu 0 hoặc 16; mỗi token có 30 tầng DeltaNet, mỗi tầng hai lần
    def stop(s):
        v = so("vh")
        if v not in ("0", "16"): return False
        i = Dau.n; Dau.n += 1
        if i // 2 % 30: return False
        print(f"token {i // 60}: đầu V {v}, đầu Q/K {so('qkh')}, beta {so('beta')}, lambda {so('decay')}, k[0..2] {so('kh[0]')} {so('kh[1]')} {so('kh[2]')}")
        if i == 0: gdb.execute("bt 3")
        return i >= 301
Dau("qwen4_moe_runtime.hpp:1159")
end
run
kill
quit
