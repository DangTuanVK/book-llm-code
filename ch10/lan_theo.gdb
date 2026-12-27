# Nội dung các thanh ghi trong vòng lặp của vec_dot_q8_0_q8_0_vnni. Chạy bằng lan_theo.sh.
set pagination off
python
import gdb
def doc(t, kieu, n):
    v = gdb.parse_and_eval(t); m = v.cast(gdb.lookup_type(kieu).array(n - 1)); return [int(m[i]) if kieu != "float" else round(float(m[i]), 4) for i in range(n)]
class Dung(gdb.Breakpoint):
    def stop(s):
        for t, k, n in (("w0", "signed char", 32), ("x0", "signed char", 32), ("ax0", "unsigned char", 32), ("p0", "int", 8)): print(f"{t:4}", doc(t, k, n)[:8 if n > 8 else 8])
        print("d0 = 0x%04x, xq[0].d = %.4f" % (int(gdb.parse_and_eval("d0")), float(gdb.parse_and_eval("xq[b].d")))); return True
Dung("kernel_gguf_qk.hpp:694")
end
run
next
next
python print("acc0", doc("acc0", "float", 8))
continue
quit
