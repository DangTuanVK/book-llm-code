"""Đo ánh xạ bộ nhớ trên một tensor: lần đọc đầu từ đĩa, lần đọc từ page cache, lần đọc khi trang đã gắn."""
import ctypes, mmap, os, resource, sys, time
from bpe import doc_gguf
TEP, TEN = sys.argv[1], sys.argv[2]; TRANG = mmap.PAGESIZE
t0 = time.perf_counter(); _, ds, goc = doc_gguf(TEP); print(f"đọc phần đầu bằng Python: {time.perf_counter() - t0:.2f} s, vùng dữ liệu bắt đầu ở byte {goc}")
lech = sorted(x[3] for x in ds) ; vt = {x[0]: x for x in ds}[TEN]
cuoi = min([x for x in lech if x > vt[3]], default=os.path.getsize(TEP) - goc)
dau = goc + vt[3]; dai = cuoi - vt[3]
print(f"{TEN}: chiều {vt[1]}, kiểu {vt[2]}, từ byte {dau}, dài {dai} byte = {dai / 1e6:.1f} MB, {dai // TRANG} trang")
fd = os.open(TEP, os.O_RDONLY); libc = ctypes.CDLL(None, use_errno=True)
def rss(): return int(next(l for l in open("/proc/self/status") if l.startswith("VmRSS")).split()[1]) / 1024
def loi(): r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_minflt, r.ru_majflt
def cham(m, nhan):
    a, r, t = loi(), rss(), time.perf_counter()
    m[dau:dau + dai:TRANG]                                   # đọc một byte của mỗi trang
    t = time.perf_counter() - t; b = loi()
    print(f"{nhan:34} {t * 1e3:9.2f} ms  {dai / t / 1e9:8.2f} GB/s  lỗi trang nhẹ {b[0] - a[0]:7}  nặng {b[1] - a[1]:6}  VmRSS {r:7.1f} -> {rss():7.1f} MiB")
def mo():
    t = time.perf_counter(); m = mmap.mmap(fd, 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ); t = time.perf_counter() - t
    print(f"mmap cả tệp {os.path.getsize(TEP) / 1e9:.2f} GB: {t * 1e6:.0f} us, VmRSS {rss():.1f} MiB"); return m
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)           # bỏ các trang của riêng tệp này khỏi page cache
m = mo(); cham(m, "1. chưa có trong page cache"); cham(m, "2. đọc lại, trang đã gắn"); m.close()
m = mo(); cham(m, "3. ánh xạ mới, có trong page cache"); m.close()
