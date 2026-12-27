# Phiên bản mã nguồn dùng cho sách

Ghi ngày 27/12/2026. Mọi trích dẫn và số dòng lấy theo các commit dưới đây. Không `git pull`.

| Ký hiệu | Repo | Nhánh/thẻ | Commit | Ngày commit | Vai trò |
|---|---|---|---|---|---|
| `tf` | [transformers](https://github.com/huggingface/transformers) | `v5.27.1` | `7c10499824af65dad91c0f7e0122ab6282d5994c` | 11/12/2026 | Đặc tả: mã tham chiếu của mô hình |
| `dee` | [dynamic-engram-engine](https://github.com/marcin-titkin/dynamic-engram-engine) | `main` | `3fc6f561672f18861554b976c9cc4a07e2771b5f` | 21/12/2026 | Mã nguồn chính được phân tích |
| `lc` | [llama.cpp](https://github.com/ggml-org/llama.cpp) | `b13729` | `a7309679fed956cbe27856a5e013835b8c658db5` | 27/12/2026 | Cài đặt đối chứng |
| -- | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | -- | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | 08/12/2026 | Thẻ mô hình, `config.json` |

- `dee` ở đây là bản gốc. Bản có vá tiếng Việt và tùy chọn `DEE_MARCH` nằm ở `LLM/dynamic-engram-engine/`; số dòng của `qwen4_moe_runtime.hpp` ở bản đó lùi 16 dòng sau dòng 373.
- `llama.cpp` là bản tải nông, `transformers` chỉ lấy ba thư mục `qwen4*`.

```bash
git clone https://github.com/marcin-titkin/dynamic-engram-engine.git
git -C dynamic-engram-engine checkout 3fc6f561672f18861554b976c9cc4a07e2771b5f
git clone --depth 1 --branch b13729 https://github.com/ggml-org/llama.cpp.git
git clone --depth 1 --branch v5.27.1 --filter=blob:none --sparse https://github.com/huggingface/transformers.git
git -C transformers sparse-checkout set src/transformers/models/qwen4_exp src/transformers/models/qwen4_moe src/transformers/models/qwen4
for f in README.md config.json generation_config.json configuration.json; do
  curl -sfL --create-dirs -o qwen4-35b-a3b/$f https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/c93e56b88723044caa5fb44d752795e41f7a0cc8/$f; done
```
