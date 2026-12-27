// Quan sát và thay thế từng phần của QSA trong mô hình thật.
//   theo_doi MÔ_HÌNH ENGRAM dai VĂN_BẢN DÒNG TIỀN_TỐ KIỂU...   prefill P token, sau đó đo từng kiểu trên cùng 640 token tiếp theo
//   theo_doi MÔ_HÌNH ENGRAM gio                                 thời gian của QSA theo vị trí, chọn thưa và dùng mọi token
// Chuỗi token của "dai": 512 token đệm, đoạn A (192), đệm tới P = 6.144, chép lại đoạn A (192), 448 token mới.
#include "qwen4_moe_runtime.hpp"
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
using namespace n100;
struct TB { double n = 0, s = 0, ss = 0; void them(double v) { ++n; s += v; ss += v * v; } double tb() const { return n ? s / n : 0; } double sd() const { return std::sqrt(std::max(0.0, ss / n - tb() * tb())); } };
constexpr int KV = 2, H = 16, D = 256, TANG = 10, A0 = 512, LA = 192, MOI = 448, NS = 2048;
static int NT = 24;
struct Kho { std::vector<float> K, V; explicit Kho(std::size_t n = 0) : K(n), V(n) {} };      // [tầng][vị trí][đầu KV][256]
// Lượng tử hóa đối xứng, một hệ số cho mỗi vector, rồi giải nén: bits = 8 là cách của engine
static void nen(const float *x, float *y, int bits) {
    if (!bits) { std::copy(x, x + D, y); return; }
    float a = 0; for (int i = 0; i < D; ++i) a = std::max(a, std::fabs(x[i])); const int m = (1 << (bits - 1)) - 1; const float s = _cvtsh_ss(gguf_f32_to_f16(a / m)); if (s == 0) { std::fill(y, y + D, 0.f); return; }
    const float g = 1 / s; for (int i = 0; i < D; ++i) y[i] = s * std::nearbyint(std::clamp(x[i] * g, float(-m), float(m)));
}
static float tich(const float *a, const float *b) { __m256 s = _mm256_setzero_ps(); for (int i = 0; i < D; i += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s); return hsum256_ps_qk(s); }
int main(int argc, char **argv) {
    const std::string viec = argv[3]; if (std::getenv("NT")) NT = std::atoi(std::getenv("NT")); const int P = std::getenv("P") ? std::atoi(std::getenv("P")) : 6144;
    GgufModelFile g; g.open_and_parse(argv[1]); static Qwen4MoeRuntime rt; const int DAI = viec == "gio" ? 65600 : P + LA + MOI + 8;
    rt.load_native(g, argv[2], NT, DAI); rt.use_1bit_lm_head = false;
    if (viec == "gio") {
        std::mt19937 r(1); for (int t = 0; t < TANG; ++t) { for (std::size_t i = 0; i < rt.k_cache[t].size(); ++i) { rt.k_cache[t].data()[i] = int8_t(r() % 255 - 127); rt.v_cache[t].data()[i] = int8_t(r() % 255 - 127); }
            for (std::size_t i = 0; i < rt.k_scale[t].size(); ++i) rt.k_scale[t].data()[i] = rt.v_scale[t].data()[i] = gguf_f32_to_f16(0.01f); for (std::size_t i = 0; i < rt.idx_k_pool[t].size(); ++i) rt.idx_k_pool[t].data()[i] = gguf_f32_to_f16(float(r() % 200) / 100 - 1); }
        rt.profile_dense = true;
        for (int kieu = 0; kieu < 2; ++kieu) { khi_qsa = nullptr; if (kieu) khi_qsa = [](const LanQsa &d) { d.chon->clear(); return false; };
            for (int p : {512, 1024, 2020, 2100, 4096, 8192, 16384, 32768, 65536}) { rt.reset_state(); std::vector<double> q, c; double w[3] = {}; for (int i = 0; i < 24; ++i) { if (i == 8) std::fill(gio_qsa, gio_qsa + 3, 0.0); const double t0 = Qwen4MoeRuntime::now_ms(); const auto u = rt.forward_token(1000 + i, p + i, false); if (i >= 8) { q.push_back(u.dense_qsa_ms); c.push_back(Qwen4MoeRuntime::now_ms() - t0); } }
                for (int i = 0; i < 3; ++i) w[i] = gio_qsa[i] / 16; std::sort(q.begin(), q.end()); std::sort(c.begin(), c.end()); std::printf("%s %5d token: QSA %.3f ms (tứ phân vị %.3f-%.3f), cả token %.2f ms; bộ chỉ mục: khóa thô %.3f, Query phụ %.3f, chấm điểm và chọn %.3f ms\n", kieu ? "đầy đủ" : "thưa  ", p, q[8], q[4], q[12], c[8], w[0], w[1], w[2]); std::fflush(stdout); } }
        return 0;
    }
    std::string dong; { std::ifstream f(argv[4]); for (int i = 0; i <= std::atoi(argv[5]); ++i) std::getline(f, dong); } const std::string tt = argv[6];
    std::vector<std::string> o; { std::size_t a = 0, b; while ((b = dong.find('\t', a)) != std::string::npos) { o.push_back(dong.substr(a, b - a)); a = b + 1; } o.push_back(dong.substr(a)); }
    std::vector<int32_t> A = g.encode(o[1]), F = g.encode(o[2]), M = g.encode(o[3]), m; if (int(A.size()) < LA || int(F.size()) < P - LA || int(M.size()) < MOI + 1) { std::printf("văn bản ngắn: %zu %zu %zu\n", A.size(), F.size(), M.size()); return 1; }
    m.assign(F.begin(), F.begin() + A0); m.insert(m.end(), A.begin(), A.begin() + LA); m.insert(m.end(), F.begin() + A0, F.begin() + P - LA); m.insert(m.end(), A.begin(), A.begin() + LA); m.insert(m.end(), M.begin(), M.begin() + MOI + 1);
    const int N = P + LA + MOI; const std::size_t B = std::size_t(N) * KV * D; Kho goc(B * TANG), dung(B * TANG); int bits = 8; auto o_ = [&](int t, int p, int kv) { return (std::size_t(t) * N + p) * KV * D + std::size_t(kv) * D; };
    std::FILE *fx = std::fopen((tt + ".x").c_str(), "wb"), *fo = std::fopen((tt + ".o").c_str(), "wb"); bool ghi_x = true;
    auto luu = [&](const LanQsa &d) { for (int kv = 0; kv < KV; ++kv) { const auto i = o_(d.gqi, d.pos, kv); std::copy(d.k + kv * D, d.k + kv * D + D, &goc.K[i]); std::copy(d.v + kv * D, d.v + kv * D + D, &goc.V[i]); nen(&goc.K[i], &dung.K[i], bits); nen(&goc.V[i], &dung.V[i], bits); }
        if (ghi_x && (d.gqi == 0 || d.gqi == 5)) std::fwrite(d.x, 4, 2048, fx); };
    khi_qsa = [&](const LanQsa &d) { luu(d); return false; };
    const double t0 = Qwen4MoeRuntime::now_ms(); for (int p = 0; p < P; ++p) rt.forward_token(m[p], p, false); std::fprintf(stderr, "prefill %.0f s\n", (Qwen4MoeRuntime::now_ms() - t0) / 1000);
    // Trạng thái tại P; KV cache và khóa gộp sau P được ghi lại ở mỗi lượt nên không cần lưu
    const std::vector<uint16_t> s1(rt.dn_state.data(), rt.dn_state.data() + rt.dn_state.size()); const std::vector<float> s2(rt.dn_conv_state.data(), rt.dn_conv_state.data() + rt.dn_conv_state.size()), s3 = rt.ple_conv_state; std::vector<std::vector<float>> s4; for (auto &r : rt.idx_k_raw) s4.emplace_back(r.data(), r.data() + r.size());
    std::vector<double> ce0; std::mt19937 ng(7);
    // Thống kê: khối lượng softmax (trên mọi token, KV FP32) rơi vào từng tập con
    struct TK { TB chon, cua_so, ngau, tot, dau, nguon; }; std::vector<TK> tk(TANG); std::vector<TB> tuoi(8); TB cong;
    for (int a = 7; a < argc; ++a) {
        const std::string t = argv[a]; bits = t == "fp32" ? 0 : t == "kv4" ? 4 : t == "kv3" ? 3 : 8; ghi_x = t == "goc" && a == 7;
        std::copy(s1.begin(), s1.end(), rt.dn_state.data()); std::copy(s2.begin(), s2.end(), rt.dn_conv_state.data()); rt.ple_conv_state = s3; for (int i = 0; i < TANG; ++i) std::copy(s4[i].begin(), s4[i].end(), rt.idx_k_raw[i].data()); rt.token_history.resize(P);
        const bool tu_tinh = t == "kiem" || t == "fp32" || t == "kv4" || t == "kv3";
        #pragma omp parallel for num_threads(NT)
        for (std::size_t i = 0; i < std::size_t(TANG) * N * KV; ++i) if (int(i / KV % N) < P) { nen(&goc.K[i * D], &dung.K[i * D], bits); nen(&goc.V[i * D], &dung.V[i * D], bits); }
        khi_qsa = [&](const LanQsa &d) {
            luu(d); std::vector<int> &c = *d.chon; const int n = d.pos + 1, duoi = n / 4 * 4;
            if (ghi_x && (d.gqi == 0 || d.gqi == 5)) { const int u[2] = {d.pos, int(c.size())}; std::fwrite(u, 4, 2, fo); std::fwrite(c.data(), 4, c.size(), fo); }
            if (t == "thong_ke") {
                std::vector<char> ch(n, 0); for (int i : c) ch[i] = 1; const int k = n / 4; static double w1[H], w2[H], w4[H], w5[H], w6[H], ag[H][8];
                #pragma omp parallel for num_threads(NT)
                for (int h = 0; h < H; ++h) { std::vector<double> s(n); double mx = -1e300, z = 0; for (int p = 0; p < n; ++p) { s[p] = tich(d.q + h * D, &goc.K[o_(d.gqi, p, h / 8)]) / 16; mx = std::max(mx, s[p]); } for (double &x : s) z += x = std::exp(x - mx); for (double &x : s) x /= z;
                    w1[h] = w2[h] = w4[h] = w6[h] = 0; std::fill(ag[h], ag[h] + 8, 0.0); std::vector<double> kh(k, 0.0); for (int p = 0; p < n; ++p) { if (ch[p]) w1[h] += s[p]; if (p >= n - NS) w2[h] += s[p]; if (p < duoi) kh[p / 4] += s[p]; else w4[h] += s[p]; if (d.pos < P + LA && p >= A0 && p < A0 + LA) w6[h] += s[p]; ag[h][std::min(7, int(std::log2(double(n - p)) / 2))] += s[p]; }
                    std::nth_element(kh.begin(), kh.begin() + 511, kh.end(), std::greater<>()); for (int i = 0; i < 512; ++i) w4[h] += kh[i]; w5[h] = s[0]; }
                TK &q = tk[d.gqi]; for (int h = 0; h < H; ++h) { q.chon.them(w1[h]); q.cua_so.them(w2[h]); q.tot.them(w4[h]); q.dau.them(w5[h]); if (d.pos >= P + 16 && d.pos < P + LA) q.nguon.them(w6[h]); for (int i = 0; i < 8; ++i) tuoi[i].them(ag[h][i]); } q.ngau.them(double(c.size()) / n);
                if (d.pos >= P + 16 && d.pos < P + LA) { static std::vector<TB> tr(TANG); static int dem = 0; const int ng_ = d.pos - P + A0; tr[d.gqi].them(ng_ + 1 < n && ch[ng_ + 1]); if (++dem == TANG * (LA - 16)) { std::printf("trung"); for (auto &x : tr) std::printf(" %.3f", x.tb()); std::printf("\n"); } }
                for (int i = 0; i < H * D; ++i) cong.them(1 / (1 + std::exp(-d.g[i])));
            }
            if (t == "day_du") c.clear();
            if (t == "gan_nhat") { c.clear(); for (int p = n - NS; p < n; ++p) c.push_back(p); }
            if (t == "ngau_nhien") { std::vector<int> b(n / 4); for (int i = 0; i < int(b.size()); ++i) b[i] = i; std::shuffle(b.begin(), b.end(), ng); b.resize(512); std::sort(b.begin(), b.end()); c.clear(); for (int i : b) for (int j = 0; j < 4; ++j) c.push_back(4 * i + j); for (int p = duoi; p < n; ++p) c.push_back(p); }
            if (t == "khong_duoi") while (!c.empty() && c.back() >= duoi) c.pop_back();
            if (t == "cong_mo") std::fill(d.g, d.g + H * D, 30.f);
            if (!tu_tinh) return false;
            #pragma omp parallel for num_threads(NT)
            for (int h = 0; h < H; ++h) { std::vector<float> s(c.size()); float mx = -1e30f, z = 0; for (std::size_t i = 0; i < c.size(); ++i) { s[i] = tich(d.q + h * D, &dung.K[o_(d.gqi, c[i], h / 8)]) / 16; mx = std::max(mx, s[i]); } for (float &x : s) z += x = std::exp(x - mx);
                float *y = d.o + h * D; std::fill(y, y + D, 0.f); for (std::size_t i = 0; i < c.size(); ++i) { const float w = s[i] / z, *v = &dung.V[o_(d.gqi, c[i], h / 8)]; for (int j = 0; j < D; ++j) y[j] += w * v[j]; } for (int j = 0; j < D; ++j) y[j] /= 1 + std::exp(-d.g[h * D + j]); }
            return true; };
        std::vector<double> ce; for (int p = P; p < N; ++p) { rt.forward_token(m[p], p, true); const float *l = rt.logits.data(); float mx = l[0]; for (int v = 1; v < rt.vocab_size; ++v) mx = std::max(mx, l[v]); double z = 0; for (int v = 0; v < rt.vocab_size; ++v) z += std::exp(double(l[v] - mx)); ce.push_back(std::log(z) + mx - l[m[p + 1]]); }
        if (ce0.empty()) ce0 = ce; TB c1, d1, c2, d2; for (int i = 0; i < int(ce.size()); ++i) if (i >= 16 && i < LA - 1) c1.them(ce[i]), d1.them(ce[i] - ce0[i]); else if (i >= LA) c2.them(ce[i]), d2.them(ce[i] - ce0[i]);
        std::printf("%-10s %s chép %.4f (%+.4f ± %.4f) mới %.4f (%+.4f ± %.4f)\n", t.c_str(), o[0].c_str(), c1.tb(), d1.tb(), d1.sd() / std::sqrt(d1.n), c2.tb(), d2.tb(), d2.sd() / std::sqrt(d2.n)); std::fflush(stdout);
        if (t == "goc" && a == 7) { std::fclose(fx); std::fclose(fo); }
    }
    if (cong.n) { std::printf("cổng trung bình %.4f sd %.4f\n# tầng | chọn | 2.048 gần nhất | 512 khối tốt nhất của từng đầu | tỉ lệ token được chọn | token 0 | đoạn A gốc khi đang chép\n", cong.tb(), cong.sd());
        for (int i = 0; i < TANG; ++i) std::printf("tang %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f\n", 4 * i + 3, tk[i].chon.tb(), tk[i].cua_so.tb(), tk[i].tot.tb(), tk[i].ngau.tb(), tk[i].dau.tb(), tk[i].nguon.tb());
        std::printf("khoảng cách 1-3, 4-15, 16-63, 64-255, 256-1023, 1024-4095, 4096-:"); for (int i = 0; i < 7; ++i) std::printf(" %.4f", tuoi[i].tb()); std::printf("\n"); }
}
