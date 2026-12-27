// Thay từng loại ma trận của nhánh --native bằng bản nén, chọn theo loại và theo tầng. Dùng để tìm phần nào của mô hình làm mất chất lượng.
#pragma once
#include "kernel_a2_4l_tile256.hpp"
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
namespace nen {
using namespace n100;
// Loại ma trận: đầu vào và đầu ra của khối trộn (DeltaNet, QSA); chuyên gia dùng chung (cổng + nội dung, ra); chuyên gia được chọn (cổng + nội dung, ra)
enum Lop { VAO, RA, CHUNG_GU, CHUNG_D, CG_GU, CG_D, SO_LOP };
inline const char *TEN[SO_LOP] = {"trộn, vào", "trộn, ra", "dùng chung, cổng+nd", "dùng chung, ra", "chuyên gia, cổng+nd", "chuyên gia, ra"};
inline const int HAT[SO_LOP] = {0, 1, 2, 3, 2, 4}, COT[SO_LOP] = {2048, 4096, 2048, 512, 2048, 512};
// Cách nén. kieu 0: giữ nguyên; 2, 3: A2-4L, A2-8L của engine; 12...16: giả lập 2^(kieu-10) mức, cùng thiết kế, tính bằng FP32.
struct CauHinh {
    int kieu[SO_LOP]{}; bool hc4 = false, bia = false /* chuyên gia ở tầng 0-3 và 38-39 dùng A2-8L */, xoay = true, x_dung = false /* giả lập: không lượng tử hóa x */; int bo_s = 0;
};
inline CauHinh ch; inline bool bat = false; // bat: công tắc theo từng token
struct ThongKe { std::vector<float> max; std::vector<double> bp; long n = 0; };
inline ThongKe tk[SO_LOP][40]; inline bool ghi = false, do_loi = false;
inline double loi[SO_LOP][40], tin[SO_LOP][40];
// Bộ hệ số làm trơn: s[bộ][lớp][tầng][k]. Bộ 0 không dùng.
inline std::vector<float> s[8][SO_LOP][40], si[8][SO_LOP][40];
// Chép ô nén sang vùng nhớ thường: AlignedBuffer mặc định làm tròn mỗi ma trận lên trang 2 MB, tốn hàng chục GB khi có hàng chục nghìn ma trận nhỏ.
struct Goi { int kieu; AlignedBuffer<uint8_t> o; std::vector<int8_t> q; std::vector<float> al; };
inline AlignedBuffer<uint8_t> chep(const AlignedBuffer<uint8_t> &a, std::size_t n) { AlignedBuffer<uint8_t> b(n, false); std::memcpy(b.data(), a.data(), n); return b; }
inline std::map<std::tuple<const uint8_t *, int, bool, int>, std::unique_ptr<Goi>> kho;
inline uint64_t hat(int l, int lop) { return 0x40A3B000ULL + uint64_t(l) * 16 + HAT[lop]; }
inline float buoc(int muc) { return muc == 4 ? 0.4979f : muc == 8 ? 0.2930f : muc == 16 ? 0.1676f : muc == 32 ? 0.0940f : 0.0520f; } // nửa bước tối ưu cho phân phối chuẩn
inline void xoay_x(const float *x, const float *is, int K, uint64_t h, bool xoay, bool x_dung, float *o) {
    float r[256]; fill_rademacher_256(r, h);
    for (int g = 0; g < K; g += 256) {
        alignas(32) float b[256]; for (int i = 0; i < 256; ++i) b[i] = x[g + i] * (is ? is[g + i] : 1) * (xoay ? r[i] : 1); if (xoay) fwht256_inplace(b);
        if (!x_dung) { float m = 1e-12f; for (float v : b) m = std::max(m, std::fabs(v)); for (float &v : b) v = std::nearbyint(v / m * 31) * m / 31; }
        std::copy(b, b + 256, o + g); } }
inline Goi *goi(int lop, int l, const uint8_t *W, uint32_t t, int M, int K, int kieu, int nt) {
    auto &p = kho[{W, kieu, ch.xoay, ch.bo_s}]; if (p) return p.get();
    p = std::make_unique<Goi>(); p->kieu = kieu; const float *sm = ch.bo_s ? s[ch.bo_s][lop][l].data() : nullptr; const uint64_t h = hat(l, lop);
    if (kieu == 2) { const auto a = pack_a2_4l_tile256_from_gguf(W, t, M, K, ch.xoay, h, nt, sm); p->o = chep(a.data, a.byte_size()); } else if (kieu == 3) { const auto a = pack_a2_8l_tile256_from_gguf(W, t, M, K, ch.xoay, h, nt, sm); p->o = chep(a.data, a.byte_size()); }
    else {
        const int muc = 1 << (kieu - 10); p->q.resize(size_t(M) * K); p->al.resize(size_t(M) * (K / 256)); float r[256]; fill_rademacher_256(r, h); const size_t rb = ggml_row_bytes(t, K);
        #pragma omp parallel for num_threads(nt)
        for (int i = 0; i < M; ++i) { std::vector<float> wv(K); float *w = wv.data(); dequant_row_ggml(W + i * rb, t, w, K); if (sm) for (int k = 0; k < K; ++k) w[k] *= sm[k];
            for (int g = 0; g < K; g += 256) { alignas(32) float b[256]; for (int k = 0; k < 256; ++k) b[k] = w[g + k] * (ch.xoay ? r[k] : 1); if (ch.xoay) fwht256_inplace(b);
                double v = 0, tu = 0, mau = 0; for (float z : b) v += double(z) * z; const float d = 2 * buoc(muc) * std::sqrt(v / 256) + 1e-20f; float q[256];
                for (int k = 0; k < 256; ++k) { q[k] = 2 * std::clamp(int(std::floor(b[k] / d)) + muc / 2, 0, muc - 1) - (muc - 1); tu += double(b[k]) * q[k]; mau += double(q[k]) * q[k]; }
                p->al[size_t(i) * (K / 256) + g / 256] = float(tu / mau); for (int k = 0; k < 256; ++k) p->q[size_t(i) * K + g + k] = int8_t(q[k]); } }
    }
    return p.get();
}
inline void nhan(int lop, int l, const uint8_t *W, uint32_t t, const float *x, float *y, int M, int K, int nt) {
    if (ghi) { auto &c = tk[lop][l]; if (c.max.empty()) { c.max.assign(K, 0); c.bp.assign(K, 0); } for (int k = 0; k < K; ++k) { c.max[k] = std::max(c.max[k], std::fabs(x[k])); c.bp[k] += double(x[k]) * x[k]; } ++c.n; }
    int kieu = ch.kieu[lop]; if (ch.bia && lop == CG_GU && kieu == 2 && (l < 4 || l >= 38)) kieu = 3;
    if (!bat || !kieu) { gemv_ggml_avx2(W, t, x, y, M, K, nt); return; }
    static thread_local A24LTile256Activation act[SO_LOP]; const float *is = ch.bo_s ? si[ch.bo_s][lop][l].data() : nullptr; Goi *g = goi(lop, l, W, t, M, K, kieu, nt);
    if (kieu < 10) { prepare_a2_4l_tile256_act(x, K, ch.xoay, hat(l, lop), act[lop], is); if (kieu == 2) gemv_a2_4l_tile256_raw(g->o.data(), M, K, act[lop], y, nt); else gemv_a2_8l_tile256_raw(g->o.data(), M, K, act[lop], y, nt); }
    else { alignas(64) float z[4096]; xoay_x(x, is, K, hat(l, lop), ch.xoay, ch.x_dung, z); const int8_t *q = g->q.data(); const float *al = g->al.data();
        #pragma omp parallel for num_threads(nt)
        for (int i = 0; i < M; ++i) { double c = 0; for (int b = 0; b < K / 256; ++b) { float d = 0; const int8_t *w = q + size_t(i) * K + b * 256; const float *zb = z + b * 256;
                #pragma omp simd reduction(+ : d)
                for (int k = 0; k < 256; ++k) d += float(w[k]) * zb[k];
                c += double(d) * al[size_t(i) * (K / 256) + b]; }
            y[i] = float(c); } }
    if (do_loi) { std::vector<float> y0(M); gemv_ggml_avx2(W, t, x, y0.data(), M, K, nt); double a = 0, b = 0; for (int i = 0; i < M; ++i) { a += double(y0[i]) * y0[i]; b += double(y0[i] - y[i]) * (y0[i] - y[i]); } if (a > 0) { tin[lop][l] += 1; loi[lop][l] += b / a; } std::copy(y0.begin(), y0.end(), y); }
}
} // namespace nen
