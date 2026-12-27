# Mã nguồn của sách "Suy luận LLM chuyên sâu"

Mã ví dụ đi kèm sách **Suy luận LLM chuyên sâu** (TS. Đặng Minh Tuấn). Các con số, bảng và kết quả in trong sách
do các chương trình ở đây sinh ra; đầu ra gốc lưu ở `chN/ket-qua/`. Trong sách, đường dẫn bắt đầu bằng `code/`
tính từ thư mục gốc của kho sách. Sách đang được viết, nên kho này được bổ sung theo từng chương.

| Thư mục | Nội dung |
|---|---|
| `chung/` | Huấn luyện microGPT và lấy các hàm suy luận, dùng cho chương 1, 2 |
| `ch1/`, `ch2/` | Embedding, attention, hàm GPT, lấy mẫu (Python thuần) |
| `ch3/` | Đếm byte, đo băng thông và thời gian của engine |
| `ch4/` | Tệp GGUF, BPE, tokenizer tiếng Việt |
| `ch5/` | Lượng tử hóa: giải nén, sai số, tích vô hướng |
| `ch6/` | Gated Residual: theo dõi bốn nhánh dư, thay từng thành phần, đo tốc độ |
| `ch7/` | Gated DeltaNet: ví dụ tính tay, sức chứa, theo dõi ma trận trạng thái, thay từng thành phần, đo thời gian |
| `ch8/` | Attention thưa QSA và KV cache: ví dụ tính tay, đối chiếu bộ chỉ mục với trọng số gốc, thay cách chọn token và số bit, đo thời gian theo độ dài |
| `ch9/` | MoE, Engram và đầu ra: hàm băm, thống kê chuyên gia, thay từng thành phần, đọc SSD, phép sàng 1 bit |
| `ch10/` | Kernel SIMD: đo độ trễ của lệnh, các bước tối ưu một tích vô hướng, kernel Q4_K, Q5_K, Q6_K và BF16 viết lại, kiểm tính đúng, đo trên cả mô hình |
| `ch11/` | Đa luồng và I/O: chi phí của vùng song song, ba cách chia khối MoE, NUMA, nhiều vector trong một lần đọc, đọc SSD, mô phỏng cache chuyên gia, dự đoán thời gian một token, nút NUMA chứa trang của tệp trọng số |
| `ch12/` | Nén 2-3 bit: ví dụ nhỏ tính tay, đọc lại nhật ký của tác giả, nén riêng từng loại ma trận, SNR đầu ra, tách sai số tích lũy trong trạng thái, tốc độ kernel tra bảng |
| `ch13/` | Suy đoán token: ví dụ nhỏ tính tay, ghi token thật cùng nháp MTP trên tám loại yêu cầu, mô phỏng các chính sách suy đoán |
| `ch14/` | Đo chất lượng: chấm điểm logit từ nhật ký, khoảng tin cậy, so sánh cặp, đo tốc độ và cổng chất lượng của các cấu hình, chạy trắc nghiệm tiếng Việt |
| `ch15/` | Bộ nhớ người dùng: truy hồi của engine so với BM25, ghép KV có và không có trạng thái DeltaNet, tác dụng riêng của tệp `.engram_delta`, kho đoạn văn hư cấu để thử, phân tích các câu truy hồi sai |
| `phuluc/` | Kiểm mã trích, sinh bảng tra mã nguồn (`bang_tra.py`) và dựng một chương (cần kho sách) |

## Chuẩn bị

- Python 3.11, chỉ dùng thư viện chuẩn trừ khi đầu tệp ghi khác. Chương trình C++ cần GCC 13 và CPU có AVX-512 VNNI.
- Mã nguồn được phân tích đặt ở `../code-llm/`, đúng commit trong `VERSIONS.md`; `microgpt.py` ở `../code-llm/microgpt/`
  hoặc đặt biến `MICROGPT`.
- Chương 3 đến 15 cần mô hình Qwen4-35B-A3B dạng GGUF. Các script nhận đường dẫn qua tham số; `LC` là thư mục llama.cpp đã build.
- Ngữ liệu của chương 4, 6, 7, 8, 9 và 10 là Belebele (`facebook/belebele` trên Hugging Face, giấy phép CC BY-SA 4.0): lưu hai tệp
  `eng_Latn` và `vie_Latn` thành `ch4/du-lieu/bel_en.jsonl` và `bel_vi.jsonl`. Dữ liệu này không nằm trong kho.
- `ch11/` dùng thêm nhật ký chuyên gia `.moe` và tệp `do.tsv` do các script của `ch9/` tạo ra.

## Giấy phép

MIT, xem `LICENSE`. `ch4/va_loc_tu_vung.patch` sửa mã của dynamic-engram-engine (Apache License 2.0) và theo giấy phép của
dự án đó. Chương trình của sách gọi thư viện của các dự án ở `VERSIONS.md` nhưng không chép mã của chúng.
