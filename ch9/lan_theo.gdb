# Thứ tự của Engram, MoE và lớp đầu ra ở token đầu tiên. Chạy bằng lan_theo.sh.
set pagination off
set confirm off
set breakpoint pending on
python
import gdb
n = 0
def dong(): return gdb.selected_frame().older().find_sal()
class Dung(gdb.Breakpoint):
    dem = 0
    def stop(s):
        global n; f = gdb.selected_frame()
        if "_omp_fn" in (f.name() or ""): return False
        s.dem += 1; return s.lam(f)
class Gui(Dung):
    def lam(s, f):
        if s.dem == 1: print("gửi yêu cầu đọc Engram, B =", int(f.read_var("B")), "hàng", [int(f.read_var("row_ids_flat")[i]) for i in range(16)]); gdb.execute("bt 4")
class Cho(Dung):
    def lam(s, f):
        if s.dem == 1: print("chờ và giải nén Engram, sau", Chon_.dem, "lần chọn chuyên gia")
class Tron(Dung):
    def lam(s, f):
        if s.dem == 1: print("trộn Engram: conv_kernel =", int(f.read_var("conv_kernel")), "dilation =", int(f.read_var("dilation")), "t_ple_key =", int(f.read_var("t_ple_key"))); gdb.execute("bt 3")
class Chon(Dung):
    def lam(s, f):
        if s.dem in (1, 2, 20, 40): p = f.read_var("top8"); print(f"tầng {s.dem - 1}: " + " ".join(f"{int(p[i]['second'])}:{float(p[i]['first']):.4f}" for i in range(8)))
class Sang(Dung):
    def lam(s, f): print("lớp đầu ra: k_cand =", int(f.read_var("k_cand")), "sau", Chon_.dem, "lần chọn chuyên gia"); gdb.execute("bt 3"); return True
Gui("submit_async_batch"); Cho("wait_and_dequant_batch"); Tron("qwen4_ple_forward_token"); Chon_ = Chon("select_moe_top_p"); Sang("forward_q8_0_1bit_sieve")
end
run
kill
quit
