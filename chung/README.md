# Phần dùng chung

- `microgpt_ham.py`: lấy các hàm suy luận của `microgpt.py` mà không chạy huấn luyện.
- `huan_luyen.py`: chạy nguyên văn `microgpt.py`, ghi `trong_so.json` (khoảng 2 phút).
- `huan_luyen_dai.py N`: như trên với N bước, ghi `trong_so_N.json`.

Các chương trình ở `ch1/` và `ch2/` dùng `trong_so.json`. Hình bản đồ trọng số và cột "4.000 bước" của chương 1 dùng bản kia:

    TRONG_SO=trong_so_4000.json python3.11 code/ch1/attention_that.py
    TRONG_SO=trong_so_4000.json python3.11 code/ch1/tat_dau.py
