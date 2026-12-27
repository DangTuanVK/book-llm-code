# Danh sách token mà mười tầng QSA chọn, ở vị trí cuối cùng còn dùng attention đầy đủ và ở hai vị trí sau đó. Chạy bằng lan_theo.sh.
set pagination off
set confirm off
set breakpoint pending on
python
import gdb
class Dau(gdb.Breakpoint):
    dem = 0
    def stop(s):
        p = int(gdb.parse_and_eval("pos"))
        if p not in (2047, 2050, 2075): return False
        v = gdb.parse_and_eval("sel_pos")["_M_impl"]; a = v["_M_start"]; k = int(v["_M_finish"] - a); x = [int(a[i]) for i in range(k)]
        if Dau.dem == 10: gdb.execute("bt 2")
        bo = sorted(set(range(p + 1)) - set(x)) if k else []
        print(f"vị trí {p}, tầng {4 * (Dau.dem % 10) + 3}: " + (f"chọn {k} token, cuối danh sách {x[-4:]}, bỏ {len(bo) // 4} khối, bắt đầu ở token {bo[::4]}" if k else "danh sách rỗng, đọc mọi token"))
        Dau.dem += 1; return Dau.dem >= 30
Dau("qwen4_moe_runtime.hpp:1264")
end
run
kill
quit
