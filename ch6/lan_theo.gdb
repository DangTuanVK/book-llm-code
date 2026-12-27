# In lambda của tám lần chèn đầu tiên và lần trộn đầu tiên. Chạy bằng lan_theo.sh.
set pagination off
set confirm off
set breakpoint pending on
python
import gdb, math
lam = lambda s: 2 / (1 + math.exp(-s))
class Tron(gdb.Breakpoint):
    n = 0
    def stop(s):
        f = gdb.selected_frame()
        if "_omp_fn" in (f.name() or ""): return False
        Tron.n += 1
        if Tron.n > 1: return False
        print("trộn lần 1: t_down_inject =", int(f.read_var("t_down_inject")), "t_up =", int(f.read_var("t_up")), "hc =", int(f.read_var("hc")), "n_embd =", int(f.read_var("n_embd")), "hc_lr =", int(f.read_var("hc_lr")), "num_threads =", int(f.read_var("num_threads")))
        gdb.execute("bt 4"); return False
class Chen(gdb.Breakpoint):
    n = 0
    def stop(s):
        f = gdb.selected_frame(); g = f.older(); p = f.read_var("inject"); r = f.read_var("res_hc"); Chen.n += 1
        print(f"chèn {Chen.n - 1}, gọi từ dòng {g.find_sal().line}: s =", " ".join(f"{float(p[c]):.3f}" for c in range(4)), "| lambda =", " ".join(f"{lam(float(p[c])):.4f}" for c in range(4)), "| R[c][0] =", " ".join(f"{float(r[c * 2048]):.5f}" for c in range(4)))
        return Chen.n >= 8
Tron("qwen4_hc_mix"); Chen("qwen4_hc_combine")
end
run
kill
quit
