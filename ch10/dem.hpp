// Đếm chu kỳ, lệnh và số vi lệnh gửi tới từng cổng thực thi (mã sự kiện của Ice Lake) của nhân đang chạy (không tính nhân hệ điều hành) bằng perf_event_open.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
struct Dem {
    int fc, fi, fp[5];                     // cổng 0, 1, 5, hai cổng đọc 2-3, và số lệnh đọc cắt ngang hai dòng cache
    static int mo(uint64_t c, int nhom, int loai = PERF_TYPE_HARDWARE) { perf_event_attr a; std::memset(&a, 0, sizeof a); a.type = loai; a.size = sizeof a; a.config = c; a.exclude_kernel = a.exclude_hv = 1; const int f = (int)syscall(SYS_perf_event_open, &a, 0, -1, nhom, 0); if (f < 0) { std::perror("perf_event_open"); std::exit(1); } return f; }
    Dem() : fc(mo(PERF_COUNT_HW_CPU_CYCLES, -1)), fi(mo(PERF_COUNT_HW_INSTRUCTIONS, fc)) { const uint64_t m[5] = {0x01A1, 0x02A1, 0x20A1, 0x04A1, 0x41D0}; for (int i = 0; i < 5; ++i) fp[i] = mo(m[i], fc, PERF_TYPE_RAW); }
    static uint64_t doc(int f) { uint64_t v = 0; if (read(f, &v, 8) != 8) std::exit(1); return v; }
    uint64_t chu_ky() const { return doc(fc); }
    uint64_t cong(int i) const { return doc(fp[i]); }
    uint64_t lenh() const { return doc(fi); }
};
