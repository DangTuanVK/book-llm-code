// Đo bộ truy hồi của engine (UserEngramContextIndex) trên kho đoạn văn tiếng Việt: mỗi đoạn là một tài liệu, IDF dùng chung như route_query.
// Câu hỏi có chỉ số đoạn -1 là câu không liên quan tới kho; khi cả tệp là loại này, chương trình in tỉ lệ bị chèn nhầm.
// Dùng: truy_hoi MÔ_HÌNH doan.txt hoi.tsv RA.tsv [thuong] [NGƯỠNG]   thuong: đổi cả văn bản và câu hỏi sang chữ thường Unicode trước;
// NGƯỠNG (vd. 0.1): bỏ khỏi câu hỏi những tiếng có mặt trong nhiều hơn NGƯỠNG × số đoạn
#include "user_engram_context.hpp"
#include "qwen25_gguf_tokenizer.hpp"
#include <chrono>
#include <clocale>
#include <cstring>
#include <cwctype>
#include <cstdio>
#include <fstream>
#include <sstream>
using namespace n100;
static std::string thuong(const std::string &s) { std::string o; for (std::size_t i = 0; i < s.size();) { wchar_t w; const int n = std::mbtowc(&w, &s[i], s.size() - i); if (n <= 0) { o += s[i++]; continue; } char b[8]; const int m = std::wctomb(b, std::towlower(w)); o.append(b, m); i += n; } return o; }
int main(int c, char **a) {
    std::setlocale(LC_ALL, "C.UTF-8"); const bool t = c > 5; const double ng = c > 6 ? std::atof(a[6]) : 1; GgufModelFile g; g.open_and_parse(a[1]); auto giai = [&](int32_t x) { return g.decode_token(x); };
    std::vector<UserEngramContextIndex> kho; std::unordered_map<std::string, int> df; int nw = 0; std::string d; std::ifstream f(a[2]);
    while (std::getline(f, d)) { kho.emplace_back(); kho.back().build(g.encode(t ? thuong(d) : d), giai); nw += kho.back().num_windows(); for (auto &k : kho.back().postings()) df[k.first] += UserEngramContextIndex::count_doc_windows(k.second); }
    std::ifstream h(a[3]); std::ofstream r(a[4]); int n = 0, tim = 0, dung = 0; double ms = 0;
    while (std::getline(h, d)) { std::stringstream s(d); std::string id, q; std::getline(s, id, '\t'); std::getline(s, q, '\t'); if (t) q = thuong(q); if (ng < 1) { std::stringstream u(q); std::string w, z; while (u >> w) { std::string k = w; while (!k.empty() && std::strchr("?,.:;!\"()", k.back())) k.pop_back(); const auto e = df.find(k); if (e == df.end() || e->second <= ng * kho.size()) z += w + " "; } q = z; } const auto t0 = std::chrono::steady_clock::now(); int tot = -1; double diem = 0;
        for (std::size_t i = 0; i < kho.size(); ++i) { const auto x = kho[i].retrieve(q, {}, giai, 3, 160, 1024, 4.5, -1, "", &df, nw); if (x.num_chunks && x.top_score > diem) { diem = x.top_score; tot = int(i); } }
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ++n; tim += tot >= 0; dung += tot == std::stoi(id); r << id << '\t' << tot << '\t' << diem << '\n'; }
    if (n && dung == n - tim) { std::printf("%zu đoạn, %d câu không liên quan | bị chèn %d (%.1f%%)\n", kho.size(), n, tim, 100. * tim / n); return 0; }
    std::printf("%s | %zu đoạn, %d câu | có kết quả %d (%.1f%%) | đúng đoạn %d (%.1f%% số câu, %.1f%% số lần có kết quả) | %.2f ms mỗi câu\n", ng < 1 ? "chữ thường, bỏ tiếng phổ biến" : t ? "chữ thường Unicode" : "nguyên bản", kho.size(), n, tim, 100. * tim / n, dung, 100. * dung / n, 100. * dung / std::max(tim, 1), ms / n);
}
