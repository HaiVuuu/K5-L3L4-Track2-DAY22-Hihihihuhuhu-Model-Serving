<!-- Phần nháp của Dev 1 (Kaggle GPU: Tesla T4 15360 MiB, llama.cpp commit 4e79b86) -->

## Khuyến nghị (Dữ liệu phần 3 & 4 để ghép vào bảng đầu bài)

- **Bản quant khuyến nghị:** `Qwen3-8B-Q4_K_M` (QUA gate)
- **Số slot (`-np`):** `4`
- **Knee dưới SLO (`TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms`):** `0.714` req/s (goodput max `0.628` req/s)
- **Máy đo Task 3 & 4:** Kaggle · `Tesla T4, 15360 MiB` · `Intel(R) Xeon(R) CPU @ 2.00GHz` · 31 GB RAM · `llama.cpp` commit `4e79b86`

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `max_mean_kld ≤ 0.05`; `min_same_top_pct ≥ 90 %`; `max_vi_drop_pts ≤ 5` điểm %. Lý do: giữ sai lệch phân phối thấp và đảm bảo điểm 30 tác vụ LogiX tiếng Việt không tụt quá 5 điểm %.

| Bản | GiB | tg128 (t/s) | pp512 (t/s) | mean KLD | top-1 % | VN /30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-8B-Q4_K_M.gguf` | 4.68 | 39.4 ± 0.5 | 1253 | 0.0130 | 90.98 | 24 (80.0%) | QUA |
| `Qwen3-8B-Q8_0.gguf` | 8.11 | 29.1 ± 0.1 | 1270 | 0.0000 | 100.00 | 24 (80.0%) | QUA |

*(Lưu ý: do chưa có file `Qwen3-8B-base.kld` bản BF16 từ GV, KLD được tính với `Qwen3-8B-Q8_0` làm mốc cơ sở.)*

**Nhận xét:**
- Quant tăng tốc rõ rệt ở pha **decode (`tg128`)**: `Q4_K_M` đạt `39.4 t/s`, nhanh hơn `Q8_0` (`29.1 t/s`) khoảng **35.4 %** do pha decode bị giới hạn bởi băng thông bộ nhớ (memory-bandwidth bound) và `Q4_K_M` nhỏ hơn gần một nửa (`4.68 GiB` vs `8.11 GiB`).
- Quant **không** tăng tốc pha **prefill (`pp512`)**: `1253 t/s` (`Q4_K_M`) vs `1270 t/s` (`Q8_0`), gần như tương đương vì prefill bị giới hạn bởi năng lực tính toán (compute bound).
- `Qwen3-8B-Q4_K_M` **QUA** cả Cửa 1 (`mean KLD 0.0130 ≤ 0.05`, `same-top 90.98 % ≥ 90 %`) và Cửa 3 (`24/30`, độ tụt `0.0` điểm % so với `Q8_0`), nên được chọn để phục vụ.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Thí nghiệm open-loop Poisson (`n = 20` request mỗi mức rate, `n_predict = 32`, `ignore_eos = true`, prefix chung 2.986 token đã được warm-up vào từng slot), SLO đặt trước: `TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`.

| `-np` | Knee (req/s) | Goodput max (req/s) | ITL p50 lúc tải nhẹ (ms) | ITL p50 tại knee (ms) |
|---:|---:|---:|---:|---:|
| 1 | 0.350 | 0.416 | 31 | 34 |
| 2 | 0.476 | 0.536 | 38 | 46 |
| 4 | **0.714** | **0.628** | 42 | 62 |

**Nhận xét:**
- Trên GPU `Tesla T4`, tăng số slot từ `-np 1 → 2 → 4` giúp nâng ngưỡng knee lần lượt từ `0.35` → `0.476` → **`0.714` req/s** và goodput tối đa từ `0.416` → `0.536` → **`0.628` req/s**, nhờ các request đến theo nhịp Poisson tận dụng được xử lý song song thay vì phải xếp hàng dài chờ 1 slot.
- **Đánh đổi ITL khi thêm slot:** ITL p50 tăng dần theo số slot (`31 ms` ở `-np 1` → `38–46 ms` ở `-np 2` → `42–62 ms` tại knee của `-np 4`, và lên `88 ms` ở rate `0.952/s`). Dù chậm hơn khi chia sẻ băng thông GPU giữa nhiều slot, tại knee `0.714 req/s` của `-np 4` thì ITL (`62 ms`) vẫn nằm gọn trong SLO (`≤ 100 ms`).

![Knee](../results/sweep.svg)

## Giới hạn (Phần bổ sung cho Task 3 & 4)

- Do chưa có file `BF16 base.kld` từ GV, Cửa 1 (KLD) dùng `Qwen3-8B-Q8_0` làm mốc so sánh thay cho BF16.
- Task 3 và Task 4 được đo trên GPU `Tesla T4 (15360 MiB)` của Kaggle; nếu Task 1 và Task 2 được đo trên máy khác thì tốc độ tuyệt đối giữa các phần không thể quy đổi trực tiếp sang cùng một phần cứng.
- Mỗi mức rate trong sweep chỉ gửi `20` request (`p95` là giá trị lớn thứ 19) trên tập văn bản KLD 8 chunk × 512 token và 30 câu LogiX tiếng Việt; chưa đo Cửa 2 (needle-in-a-haystack ở context dài).
