// Sàng 1 bit của lớp đầu ra: bao nhiêu token quan trọng lọt qua, và thời gian so với phép nhân đầy đủ.
//   sang MÔ_HÌNH do  X.bin TOK.bin...    chất lượng, trên các vector do theo_doi ghi
//   sang MÔ_HÌNH gio X.bin               thời gian
#include "lm_head_1bit_sieve.hpp"
#include "qwen25_gguf_tokenizer.hpp"
#include <chrono>
#include <cstdio>
#include <numeric>
using namespace n100;
constexpr int D = 2048;
template <class T> static std::vector<T> doc(const char *t) { std::FILE *f = std::fopen(t, "rb"); std::fseek(f, 0, SEEK_END); std::vector<T> v(std::ftell(f) / sizeof(T)); std::rewind(f); if (std::fread(v.data(), sizeof(T), v.size(), f) != v.size()) std::exit(1); std::fclose(f); return v; }
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    GgufModelFile g; g.open_and_parse(argv[1]); const auto &o = g.get_tensor("output.weight"); const int V = int(o.dims[1]), NT = omp_get_max_threads(); const std::size_t hang = ggml_row_bytes(o.type, D);
    AlignedBuffer<uint8_t> w(hang * V, false); std::memcpy(w.data(), g.tensor_ptr("output.weight"), hang * V);
    static FullRank1BitLmSieve s; double t0 = ms(); s.build_from_ggml(w.data(), o.type, V, D, nullptr, NT);
    std::printf("V = %d, kiểu %d, bảng đầy đủ %.1f MB, bảng 1 bit %.1f MB (%zu byte mỗi hàng), dựng %.1f s\n", V, int(o.type), hang * V / 1e6, s.packed.size() / 1e6, s.packed.size() / s.n_padded, (ms() - t0) / 1000);
    std::vector<float> l(V), l2(V);
    if (std::string(argv[2]) == "gio") {
        const auto x = doc<float>(argv[3]); const int n = int(std::min<std::size_t>(64, x.size() / D)); auto tv = [&](auto &&f) { std::vector<double> t; for (int r = 0; r < 5; ++r) for (int i = 0; i < n; ++i) { const double a = ms(); f(&x[std::size_t(i) * D]); t.push_back(ms() - a); } std::sort(t.begin(), t.end()); return t[t.size() / 2]; };
        std::printf("%d luồng: đầy đủ %.3f ms", NT, tv([&](const float *p) { gemv_ggml_avx2(w.data(), o.type, p, l.data(), V, D, NT); }));
        std::printf(", điểm 1 bit %.3f ms", tv([&](const float *p) { s.compute_coarse_scores(p, s.coarse_scores.data(), NT); }));
        for (int k : {64, 256, 1024, 4096, 16384}) std::printf(", sàng K = %d %.3f ms", k, tv([&](const float *p) { s.forward_q8_0_1bit_sieve(w.data(), p, l2.data(), NT, k); })); std::printf("\n"); return 0;
    }
    const std::vector<int> KK{20, 64, 128, 256, 512, 1024, 2048, 4096, 16384}; const int nk = int(KK.size()); std::vector<double> t1(nk), t20(nk), tn(nk), mat(nk), kl(nk), ce(nk); double n = 0, ce0 = 0, tq = 0; std::vector<int> r1s, rn; double giu[3] = {}; std::vector<int> nuc;
    for (int a = 3; a + 1 < argc; a += 2) {
        const auto x = doc<float>(argv[a]); const auto tk = doc<int32_t>(argv[a + 1]);
        for (std::size_t i = 0; i < x.size() / D; ++i) {
            const float *p = &x[i * D]; gemv_ggml_avx2(w.data(), o.type, p, l.data(), V, D, NT); s.compute_coarse_scores(p, s.coarse_scores.data(), NT); ++n;
            const int m = tk[2 * i + 1]; const float mx = *std::max_element(l.begin(), l.end()); std::vector<double> q(V); double z = 0; for (int v = 0; v < V; ++v) z += q[v] = std::exp(double(l[v] - mx)); for (double &y : q) y /= z;
            std::vector<int> th(V); std::iota(th.begin(), th.end(), 0); std::vector<int> ch = th; std::partial_sort(th.begin(), th.begin() + 2000, th.end(), [&](int b, int c) { return l[b] > l[c]; }); const float *cs = s.coarse_scores.data();
            std::sort(ch.begin(), ch.end(), [&](int b, int c) { return cs[b] > cs[c]; }); std::vector<int> hg(V); for (int j = 0; j < V; ++j) hg[ch[j]] = j;
            { double mm = 0, ma = 0, mb = 0, ab = 0; for (int v = 0; v < V; ++v) mm += l[v], ma += cs[v]; mm /= V; ma /= V; double aa = 0, bb = 0; for (int v = 0; v < V; ++v) ab += (l[v] - mm) * (cs[v] - ma), aa += (l[v] - mm) * (l[v] - mm), bb += (cs[v] - ma) * (cs[v] - ma); (void)mb; tq += ab / std::sqrt(aa * bb); }
            r1s.push_back(hg[th[0]]); rn.push_back(hg[m]); ce0 -= std::log(q[m]); { double c = 0; int k = 0; while (c < 0.95 && k < 2000) c += q[th[k++]]; nuc.push_back(k); }
            for (int j = 0; j < nk; ++j) { const int K = KK[j]; t1[j] += hg[th[0]] < K; int c = 0; for (int u = 0; u < 20; ++u) c += hg[th[u]] < K; t20[j] += c / 20.0; tn[j] += hg[m] < K; double kg = 0; for (int u = 0; u < K; ++u) kg += q[ch[u]]; mat[j] += 1 - kg; }
        }
    }
    std::sort(r1s.begin(), r1s.end()); std::sort(rn.begin(), rn.end()); std::sort(nuc.begin(), nuc.end()); auto pv = [](const std::vector<int> &v, double q) { return v[std::size_t(q * (v.size() - 1))]; };
    std::printf("%.0f token, CE %.4f, tương quan giữa điểm 1 bit và logit %.4f\nhạng 1 bit của token đứng đầu: trung vị %d, 99%% %d, lớn nhất %d; của token kế tiếp thật: trung vị %d, 90%% %d, 99%% %d, lớn nhất %d\n", n, ce0 / n, tq / n, pv(r1s, .5), pv(r1s, .99), r1s.back(), pv(rn, .5), pv(rn, .9), pv(rn, .99), rn.back());
    std::printf("số token đủ 95%% xác suất: trung vị %d, 90%% %d, 99%% %d\n# K | token đứng đầu lọt | 20 token đứng đầu lọt | token kế tiếp thật lọt | xác suất bị loại\n", pv(nuc, .5), pv(nuc, .9), pv(nuc, .99)); for (int j = 0; j < nk; ++j) std::printf("K %d | %.4f | %.4f | %.4f | %.6f\n", KK[j], t1[j] / n, t20[j] / n, tn[j] / n, mat[j] / n);
}
