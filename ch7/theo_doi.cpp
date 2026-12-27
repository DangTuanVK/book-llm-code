// Quan sát và thay thế từng phần của Gated DeltaNet trong mô hình thật.
//   theo_doi MÔ_HÌNH ENGRAM ghi VĂN_BẢN HỆ_SỐ.bin             thống kê trên văn bản dài; ghi trung bình của beta, lambda
//   theo_doi MÔ_HÌNH ENGRAM mau VĂN_BẢN MẪU.bin               ghi đầu vào x và đầu ra o của tầng 0, 16 trong văn bản đầu
//   theo_doi MÔ_HÌNH ENGRAM tat VĂN_BẢN HỆ_SỐ.bin KIỂU...     cross-entropy với từng kiểu thay thế
//   theo_doi MÔ_HÌNH ENGRAM gio VĂN_BẢN                       thời gian từng bước
// VĂN_BẢN: mỗi dòng "nhãn<TAB>nội dung". Biến môi trường N (số token đầu mỗi dòng), NT (số luồng).
#include "dn.hpp"
#include <cstdio>
#include <fstream>
#include <map>
using namespace n100;
struct TB { double n = 0, s = 0, ss = 0; void them(double v) { ++n; s += v; ss += v * v; } double tb() const { return s / n; } double sd() const { return std::sqrt(std::max(0.0, ss / n - tb() * tb())); } };
int main(int argc, char **argv) {
    const std::string viec = argv[3]; const int N = std::getenv("N") ? std::atoi(std::getenv("N")) : 256, NT = std::getenv("NT") ? std::atoi(std::getenv("NT")) : 24;
    GgufModelFile g; g.open_and_parse(argv[1]);
    static Qwen4MoeRuntime rt; rt.load_native(g, argv[2], NT, 2048); rt.use_1bit_lm_head = false;
    std::vector<std::pair<std::string, std::vector<int32_t>>> vb; std::string dong; std::ifstream f(argv[4]);
    while (std::getline(f, dong)) { const auto t = dong.find('\t'); auto m = g.encode(dong.substr(t + 1)); if (int(m.size()) > N) m.resize(N); vb.push_back({dong.substr(0, t), m}); }
    std::vector<float> S32(std::size_t(TANG) * VH * SS); int vt = 0;
    std::vector<float> hs(TANG * VH * 2);              // beta và log(lambda) trung bình
    if (viec == "ghi") {
        static TB be[TANG][VH], lo[TANG][VH]; static std::array<int, 40> tang{}; std::vector<int> hb(20), hl(20);
        struct Nho { int t0; std::vector<float> k, r; std::vector<double> tich; }; std::vector<Nho> nho; std::map<int, TB> chieu, cosn, quen;
        std::map<int, TB> sS, sO; TB dc_chieu, dc_cos; std::vector<float> S_truoc; double lon = 0;   // S_truoc: trạng thái cuối của văn bản trước, làm đối chứng
        std::map<int, TB> chuan;
        const std::size_t W = std::size_t(TANG) * VH;
        khi_dn = [&](const LanDn &d) {
            tang[d.dli] = d.l;
            const bool moc_t = (vt & (vt + 1)) == 0 || vt + 1 == N; static double es[VH], ss[VH], eo[VH], so[VH], mx[VH];
            Nho *moi = nullptr; if (vt % 128 == 64 && vt + 512 < N) { if (d.dli == 0) nho.push_back({vt, std::vector<float>(W * DH), std::vector<float>(W * DH), std::vector<double>(W, 0.0)}); moi = &nho.back(); }
            #pragma omp parallel for schedule(static) num_threads(NT)
            for (int v = 0; v < VH; ++v) {
                const int kh = v % KH; const float *q = d.Q + kh * DH, *k = d.K + kh * DH, b = q4_sigmoid(d.ba[v]), la = he_so_quen(d, v); float o2[DH]; const std::size_t w = std::size_t(d.dli) * VH + v;
                uint16_t *S = d.S + std::size_t(v) * SS; float *S2 = S32.data() + w * SS, *o = d.o + v * DH;
                buoc(S, q, k, d.V + v * DH, b, la, false, o); buoc(S2, q, k, d.V + v * DH, b, la, false, o2);
                es[v] = ss[v] = eo[v] = so[v] = mx[v] = 0;
                if (moc_t) { alignas(32) float t[8]; for (int i = 0; i < SS; i += 8) { _mm256_store_ps(t, nap(S + i)); for (int j = 0; j < 8; ++j) { const double x = t[j], y = S2[i + j]; es[v] += (x - y) * (x - y); ss[v] += y * y; mx[v] = std::max(mx[v], std::fabs(y)); } }
                    for (int r = 0; r < DH; ++r) { eo[v] += (o[r] - o2[r]) * double(o[r] - o2[r]); so[v] += double(o2[r]) * o2[r]; } }
                auto doc = [&](const float *kk, float *r) { for (int i = 0; i < DH; ++i) { double a = 0; for (int c = 0; c < DH; ++c) a += double(S2[i * DH + c]) * kk[c]; r[i] = float(a); } };
                for (Nho &m : nho) { const int n = vt - m.t0; if (n > 0 && n <= 512) { m.tich[w] += std::log(double(la));
                    if ((n & (n - 1)) == 0) { float r[DH]; doc(&m.k[w * DH], r); const float *r0 = &m.r[w * DH]; double a = 0, bb = 0, c = 0; for (int i = 0; i < DH; ++i) { a += double(r[i]) * r0[i]; bb += double(r0[i]) * r0[i]; c += double(r[i]) * r[i]; }
                        #pragma omp critical
                        { chieu[n].them(a / bb); cosn[n].them(a / std::sqrt(bb * c + 1e-300)); quen[n].them(std::exp(m.tich[w])); } } } }
                if (moi) { std::copy(k, k + DH, &moi->k[w * DH]); doc(k, &moi->r[w * DH]);
                    if (!S_truoc.empty()) { double a = 0, bb = 0, c = 0; for (int i = 0; i < DH; ++i) { double y = 0; for (int j = 0; j < DH; ++j) y += double(S_truoc[w * SS + i * DH + j]) * k[j]; const double z = moi->r[w * DH + i]; a += y * z; bb += z * z; c += y * y; }
                        #pragma omp critical
                        { dc_chieu.them(a / bb); dc_cos.them(a / std::sqrt(bb * c + 1e-300)); } } }
                ra(d, v);
            }
            for (int v = 0; v < VH; ++v) {
                const double b = q4_sigmoid(d.ba[v]), la = he_so_quen(d, v); be[d.dli][v].them(b); lo[d.dli][v].them(std::log(la)); ++hb[std::min(19, int(b * 20))]; ++hl[std::min(19, int(la * 20))];
                if (moc_t) { sS[vt + 1].them(std::sqrt(es[v] / ss[v])); sO[vt + 1].them(std::sqrt(eo[v] / so[v])); chuan[vt + 1].them(std::sqrt(ss[v])); lon = std::max(lon, mx[v]); }
            }
            return true;
        };
        for (auto &[ten, m] : vb) { rt.reset_state(); std::fill(S32.begin(), S32.end(), 0.f); nho.clear(); for (vt = 0; vt < int(m.size()); ++vt) rt.forward_token(m[vt], vt, false); S_truoc = S32; }
        std::printf("# %zu văn bản, %d token mỗi văn bản\n# độ dài | sai số tương đối của S do FP16 | của o | chuẩn Frobenius của S\n", vb.size(), N);
        for (auto &[t, x] : sS) std::printf("dai %d | %.3e | %.3e | %.4f\n", t, x.tb(), sO[t].tb(), chuan[t].tb());
        std::printf("phần tử lớn nhất của S: %.4f\n# khoảng cách | hình chiếu lên giá trị lúc ghi | cos | tích lambda\n", lon);
        for (auto &[n, x] : chieu) std::printf("nho %d | %.4f | %.4f | %.4f\n", n, x.tb(), cosn[n].tb(), quen[n].tb());
        std::printf("đối chứng (cùng Key, trạng thái cuối của văn bản trước): hình chiếu %.4f cos %.4f\n", dc_chieu.tb(), dc_cos.tb());
        std::printf("# phân bố beta, lambda theo 20 khoảng của [0; 1]\nbeta"); double tb1 = 0, tl = 0; for (int x : hb) tb1 += x; for (int x : hl) tl += x;
        for (int x : hb) std::printf(" %.4f", x / tb1); std::printf("\nlambda"); for (int x : hl) std::printf(" %.4f", x / tl); std::printf("\n# tầng | beta TB | sd theo token TB | chu kỳ bán rã (token): nhỏ nhất, trung vị, lớn nhất\n");
        for (int i = 0; i < TANG; ++i) { double b = 0, s = 0; std::vector<double> h; for (int v = 0; v < VH; ++v) { b += be[i][v].tb() / VH; s += be[i][v].sd() / VH; h.push_back(std::log(0.5) / lo[i][v].tb()); hs[i * VH + v] = float(be[i][v].tb()); hs[(TANG + i) * VH + v] = float(std::exp(lo[i][v].tb())); }
            std::sort(h.begin(), h.end()); std::printf("tang %d | %.4f | %.4f | %.1f %.1f %.1f\n", tang[i], b, s, h[0], (h[15] + h[16]) / 2, h[31]); }
        std::vector<double> h; for (int i = 0; i < TANG * VH; ++i) h.push_back(std::log(0.5) / std::log(double(hs[TANG * VH + i]))); std::sort(h.begin(), h.end()); std::printf("bán rã 960 đầu, phân vị 5 25 50 75 95: %.1f %.1f %.1f %.1f %.1f\n", h[48], h[240], h[480], h[720], h[912]);
        std::FILE *o = std::fopen(argv[5], "wb"); std::fwrite(hs.data(), 4, hs.size(), o); std::fclose(o); return 0;
    }
    auto dat = [&](const std::string &t) {      // đặt các móc theo tên kiểu
        khi_dn = nullptr; khi_conv = nullptr; if (t == "goc") return;
        if (t == "khong_conv") { khi_conv = [](int, float *c) { std::fill(c, c + 3 * 8192, 0.f); }; return; }
        Kieu k; k.fp32 = t == "fp32"; k.khong_quen = t == "khong_quen"; k.hebb = t == "hebb"; k.beta_1 = t == "beta_1"; k.tinh = t == "tinh"; if (t.rfind("dat_lai_", 0) == 0) k.dat_lai = std::atoi(t.c_str() + 8);
        khi_dn = [&, k](const LanDn &d) {
            #pragma omp parallel for schedule(static) num_threads(NT)
            for (int v = 0; v < VH; ++v) {
                const int kh = v % KH; const std::size_t w = std::size_t(d.dli) * VH + v; uint16_t *S = d.S + std::size_t(v) * SS; float *S2 = S32.data() + w * SS;
                if (k.dat_lai && vt % k.dat_lai == 0) std::memset(S, 0, SS * 2);
                float b = q4_sigmoid(d.ba[v]), la = he_so_quen(d, v); if (k.tinh) { b = hs[w]; la = hs[TANG * VH + w]; } if (k.beta_1) b = 1; if (k.khong_quen) la = 1;
                if (k.fp32) buoc(S2, d.Q + kh * DH, d.K + kh * DH, d.V + v * DH, b, la, k.hebb, d.o + v * DH); else buoc(S, d.Q + kh * DH, d.K + kh * DH, d.V + v * DH, b, la, k.hebb, d.o + v * DH);
                ra(d, v);
            }
            return true; };
    };
    if (viec == "mau") {      // o tính bằng vòng lặp của sách trên bản sao của S; engine vẫn tự cập nhật S
        std::FILE *o = std::fopen(argv[5], "wb"); static std::vector<uint16_t> S0(VH * SS); static std::vector<float> o1(VH * DH);
        khi_dn = [&](const LanDn &d) {
            std::copy(d.S, d.S + VH * SS, S0.begin()); LanDn e = d; e.o = o1.data(); for (int v = 0; v < VH; ++v) { buoc(S0.data() + v * SS, d.Q + v % KH * DH, d.K + v % KH * DH, d.V + v * DH, q4_sigmoid(d.ba[v]), he_so_quen(d, v), false, e.o + v * DH); ra(e, v); }
            if (d.l == 0 || d.l == 16) { const int kk[2] = {d.l, vt}; std::fwrite(kk, 4, 2, o); std::fwrite(d.x, 4, 2048, o); std::fwrite(o1.data(), 4, VH * DH, o); }
            return false; };
        rt.reset_state(); for (vt = 0; vt < std::min<int>(N, vb[0].second.size()); ++vt) rt.forward_token(vb[0].second[vt], vt, false); std::fclose(o); return 0;
    }
    if (viec == "gio") {
        rt.profile_dense = true;
        for (const std::string t : {"goc", "kiem", "fp32"}) {
            dat(t); rt.reset_state(); Qwen4StepStats st{}; const int n = std::min<int>(N, vb[0].second.size());
            for (vt = 0; vt < n; ++vt) { const auto u = rt.forward_token(vb[0].second[vt], vt, false); if (vt < n / 4) continue; st.dense_gemm_ms += u.dense_gemm_ms; st.dense_dn_conv_ms += u.dense_dn_conv_ms; st.dense_dn_rec_ms += u.dense_dn_rec_ms; st.dense_ms += u.dense_ms; } const double c = n - n / 4;
            std::printf("%2d luồng %-5s ms mỗi token: nhân ma trận %.3f, tích chập và chuẩn hóa %.3f, hồi quy %.3f, cả khối trộn token (gồm QSA) %.3f\n", NT, t.c_str(), st.dense_gemm_ms / c, st.dense_dn_conv_ms / c, st.dense_dn_rec_ms / c, st.dense_ms / c);
        }
        return 0;
    }
    std::FILE *o = std::fopen(argv[5], "rb"); if (!o || std::fread(hs.data(), 4, hs.size(), o) != hs.size()) std::fprintf(stderr, "không có hệ số trung bình: không dùng được kiểu tinh\n"); if (o) std::fclose(o);
    std::vector<double> goc;
    for (int a = 6; a < argc; ++a) {
        const std::string t = argv[a]; dat(t); std::vector<double> x; std::map<std::string, TB> nhan;
        for (auto &[ten, m] : vb) {
            rt.reset_state(); std::fill(S32.begin(), S32.end(), 0.f);
            for (vt = 0; vt + 1 < int(m.size()); ++vt) {
                rt.forward_token(m[vt], vt, true); const float *l = rt.logits.data(); float mx = l[0]; for (int v = 1; v < rt.vocab_size; ++v) mx = std::max(mx, l[v]);
                double z = 0; for (int v = 0; v < rt.vocab_size; ++v) z += std::exp(double(l[v] - mx)); x.push_back(std::log(z) + mx - l[m[vt + 1]]); nhan[ten].them(x.back());
            }
        }
        if (goc.empty()) goc = x; TB m, dd; for (std::size_t i = 0; i < x.size(); ++i) { m.them(x[i]); dd.them(x[i] - goc[i]); }
        std::printf("%-12s %5zu token  CE %.4f  đổi %+.4f ± %.4f ", t.c_str(), x.size(), m.tb(), dd.tb(), dd.sd() / std::sqrt(dd.n)); for (auto &[ten, q] : nhan) std::printf(" %s %.4f", ten.c_str(), q.tb()); std::printf("\n"); std::fflush(stdout);
    }
}
