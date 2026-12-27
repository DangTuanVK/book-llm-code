// Cho biết engine dùng io_uring hay nhóm luồng pread để đọc Engram trên máy đang chạy. Dùng: kiem_io ENGRAM.gguf
#include "qwen4_kernels.hpp"
#include <cstdio>
#include <filesystem>
#include <iterator>
int main(int, char **a) {
    n100::Qwen4EngramIoReader r; r.open_from_gguf(a[1], 16, 128); const auto d = std::filesystem::directory_iterator("/proc/self/task");
    std::printf("io_uring: %s, số luồng của tiến trình: %td\n", r.io->using_io_uring ? "có" : "không", std::distance(begin(d), end(d)));
}
