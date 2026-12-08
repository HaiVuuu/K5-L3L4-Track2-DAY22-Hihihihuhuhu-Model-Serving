# LAB 22 · Lựa chọn cấu hình phục vụ Trợ lý Vận hành

Nhóm: Nguyễn Đình Vũ Hải, Vũ Tiến Hùng (2A202603882), Nguyễn Đình Minh (2A202603867).

Model: Qwen3-8B · Ngày đo: 08/12/2026.

Hải thực hiện thí nghiệm quant và tải phục vụ; Hùng thực hiện tính KV cache và so sánh thứ tự prompt; Minh đối chiếu kết quả, tổng hợp báo cáo và kiểm tra bài nộp. Các phép đo sử dụng dữ liệu LogiX-VN tổng hợp trong repo.

| Thí nghiệm | Môi trường | Phiên bản engine | Thời điểm tạo kết quả (UTC+7) |
|---|---|---|---|
| Task 1 · KV cache | Windows 11, AMD64; CPU được ghi là Intel64 Family 6 Model 151 Stepping 5 | llama.cpp 1.1.1-dev, build 13070, commit `b40e0def7`; Python 3.13.17 | 08/12/2026 16:50:27 |
| Task 2 · Thứ tự prompt | Cùng máy Task 1; phần bàn giao ghi RTX 3050 8 GB, backend Vulkan | llama.cpp 1.1.1-dev, build 13070, commit `b40e0def7`; Python 3.13.17 | 08/12/2026 16:53:55 |
| Task 3 · Quant | Kaggle, Linux x86_64; Intel Xeon @ 2.00GHz, RAM 31 GB, Tesla T4 15360 MiB | llama.cpp 1.1.1-dev, build 1, commit `4e79b86`; Python 3.13.16 | 08/12/2026 17:46:00 |
| Task 4 · Sweep | Cùng môi trường Task 3 | llama.cpp 1.1.1-dev, build 1, commit `4e79b86`; Python 3.13.16 | 08/12/2026 18:08:47 |

Thông tin máy và thời gian lấy từ các file kết quả. GPU và backend của Task 2 lấy từ phần bàn giao của Hùng vì JSON chưa lưu hai trường này. Các cờ khởi chạy server có trong `server_checks[].argv`, `runs[].argv` và `curves[].argv` của các JSON tương ứng; một số thông tin offload và RAM máy Hùng chưa được lưu đầy đủ.

## Khuyến nghị

Với workload và phần cứng đã đo, nhóm chọn **llama-server, commit `4e79b86`, Qwen3-8B-Q4_K_M, 4 slot**, đặt system prompt và tool schema cố định ở đầu. Trên Tesla T4, cấu hình này đạt knee **0.714 req/s**, TTFT p95 **1.154 s**, ITL p50/p95 **61.6/86.0 ms** và goodput **0.608 req/s** tại knee. Q4_K_M qua các ngưỡng chất lượng khi đối chiếu với **Q8_0**; kết luận này có điều kiện vì chưa có base logits BF16 để kiểm tra theo mốc gốc của đề.

| Chỉ tiêu | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q4_K_M.gguf | `results/quant.json`, `results/sweep.json` |
| Số slot (`-np`) | 4 | `results/sweep.json` |
| Knee theo TTFT và độ ổn định hàng chờ (req/s) | 0.714 | `curves[np=4].knee_rate` |
| TTFT p95 tại knee (s) | 1.154 | Điểm `np=4`, `rate=0.714` |
| ITL p50 / p95 tại knee (ms) | 61.6 / 86.0 | Cùng điểm tải |
| Tốc độ hoàn thành tại knee (req/s) | 0.676 | `achieved_rps` tại knee |
| Tốc độ sinh token tại knee (token/s) | 21.557 | `throughput_tok_s` tại knee |
| Goodput tại knee (req/s) | 0.608 | `goodput_rps` tại knee |
| Request đạt đồng thời hai ngưỡng | 90% (18/20) | `slo_ok_frac` tại knee |
| SLO dùng trong phép đo | TTFT p95 ≤ 2.0 s; ITL ≤ 100 ms | `results/sweep.json.slo` |
| Gate chất lượng | Qua theo mốc Q8_0; chưa xác minh so với BF16 | `results/quant.json` và [gate.json](gate.json) |

Goodput tối đa quan sát được là **0.628 req/s** ở rate **0.952 req/s**, nhưng tại đó TTFT p95 đã lên **2.367 s**, vượt SLO. Vì vậy, khuyến nghị sử dụng goodput **0.608 req/s tại knee**. Tỷ lệ 90% ở bảng là số request cùng đạt điều kiện TTFT và ITL của phép tính goodput; hai phân vị p95 đạt ngưỡng riêng lẻ chưa bảo đảm 95% request đạt đồng thời cả hai.

## 1 · KV calculator

Với attention chuẩn và cùng kiểu dữ liệu cho K, V, bộ nhớ KV trên mỗi token được tính bằng:

```text
bytes/token = 2 × layers × kv_heads × head_dim × bytes/element
```

Hệ số 2 đầu tiên tính cho hai vector K và V. Với f16, mỗi phần tử chiếm 2 byte. Áp dụng cho năm config Qwen3 trong repo:

| Config | Số layer | KV heads | Head dimension | Byte/token, f16 | KV tại context 4096 (MiB) |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640 |

Đối chiếu với `llama-server` trên Qwen3-8B-Q4_K_M, cùng `-c 4096`, `-np 1`:

| Kiểu KV | Tính toán (MiB) | Server cấp phát (MiB) | Độ lệch |
|---|---|---|---|
| f16 | 576.00 | 576.00 | 0.00% |
| q8_0 | 306.00 | 306.00 | 0.00% |

KV q8_0 tính cả scale của block lượng tử: 34 byte cho 32 phần tử, tương đương 1.0625 byte/phần tử. Hai đối chiếu đều khớp, nằm trong mức lệch cho phép 2%. Công thức phù hợp với GQA của Qwen3; không áp dụng nguyên dạng cho model hybrid, MLA hoặc attention có cách lưu cache khác.

Nguồn: [kv.json](../results/kv.json).

## 2 · Thứ tự prompt

Phần bàn giao của Hùng ghi dự đoán rằng A có TTFT thấp hơn vì khối system prompt, luật và tool schema ổn định nằm ở đầu; B đặt thời gian thay đổi lên đầu nên giảm phần prefix khớp. Dự đoán cũng cho rằng `--cache-reuse 256` không khắc phục được trường hợp B. Kết quả đo phù hợp với dự đoán được ghi lại, nhưng bộ bàn giao chưa có ghi chú riêng có thời điểm để xác minh dự đoán đã được lưu trước khi chạy.

Thí nghiệm dùng Qwen3-8B-Q4_K_M, 1 slot, context 8192, 20 lượt cho mỗi biến thể và 8 token đầu ra mỗi lượt. Starter có lượt warm-up riêng trước các lượt được ghi nhận. Cả 60 request đều thành công.

| Bố cục | Cache reuse | Số lượt | TTFT trung vị (ms) | Cache_n trung vị | Prompt_n trung vị |
|---|---|---|---|---|---|
| A | 0 | 20 | 96 | 2990 | 42.5 |
| B | 0 | 20 | 2586 | 14 | 3018.5 |
| B | 256 | 20 | 2571 | 14 | 3018.5 |

B chậm hơn A khoảng **27 lần**. Các số `cache_n` và `prompt_n` cho thấy khác biệt xuất phát từ phần prompt được tái sử dụng: A lấy lại khoảng 2990 token từ cache, còn B chỉ lấy lại 14 token và phải tính lại khoảng 3018.5 token. Thêm `--cache-reuse 256` gần như không thay đổi kết quả B trong lượt đo này.

Với `--trim-demo`, request mới bỏ một đoạn ghi chú ở đầu thay vì thay token thời gian. Khi reuse bằng 0, server lấy lại 3 token, tính lại 3000 token và TTFT là **2563 ms**. Với reuse bằng 256, server lấy lại 3002 token, chỉ tính 1 token và TTFT còn **192 ms**. Kết quả cho thấy việc bỏ một đoạn prompt và việc thay một token ở đầu có hành vi cache khác nhau trong phiên bản engine đã dùng.

![TTFT theo lượt](../results/prompt_order.svg)

Nguồn: [prompt_order.json](../results/prompt_order.json).

## 3 · Quant ladder và gate

Ba ngưỡng trong [gate.json](gate.json) là mean KLD ≤ **0.05**, same-top ≥ **90%**, và điểm tác vụ tiếng Việt không giảm quá **5 điểm phần trăm** so với model tham chiếu. Mục tiêu là hạn chế sai lệch phân phối và suy giảm trên 30 tác vụ LogiX. Metadata của kết quả ghi thời điểm sửa gate là `2026-12-08T10:44:05`, trước thời điểm tạo `quant.json` là `2026-12-08T10:46:00+0000`.

Do chưa có file base logits BF16 do giảng viên cấp, phép đo dùng **`Qwen3-8B-Q8_0.kld` làm mốc KLD**. Các giá trị và trạng thái gate dưới đây đều được hiểu theo mốc Q8_0 này.

Mỗi bản quant được đo tốc độ **5 lần**, báo cáo mean ± độ lệch chuẩn. Phép đo KLD dùng context **512**, **8 chunk**; điểm tiếng Việt được tính trên **30 câu**.

| Bản quant | GiB | tg128 (token/s) | pp512 (token/s) | Mean KLD | Same-top (%) | PPL ratio | Việt đúng/tổng | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B-Q4_K_M.gguf | 4.68 | 39.4 ± 0.5 | 1253.0 ± 2.9 | 0.013012 | 90.98 | 1.011202 | 24/30 | Qua theo mốc Q8_0 |
| Qwen3-8B-Q8_0.gguf | 8.11 | 29.1 ± 0.1 | 1269.9 ± 3.1 | 0.000000 | 100.00 | 0.999999 | 24/30 | Qua theo mốc Q8_0 |

Q4_K_M đạt **39.4 ± 0.5 token/s** ở decode, cao hơn Q8_0 (**29.1 ± 0.1 token/s**) khoảng **35.3%** khi tính từ số chưa làm tròn. Kích thước file giảm từ 8.11 xuống 4.68 GiB. Prefill của Q4_K_M là **1253.0 ± 2.9 token/s**, thấp hơn Q8_0 (**1269.9 ± 3.1 token/s**) khoảng **1.33%**; lượt đo này cho thấy lợi ích tốc độ ở decode, còn prefill không tăng.

Q4_K_M qua Cửa 1 với KLD **0.013012 ≤ 0.05** và same-top **90.98% ≥ 90%** so với Q8_0. Cả hai bản đúng **24/30 câu (80.0%)**; độ tụt so với bản tham chiếu Q8_0 bằng **0.0 điểm phần trăm**, nên đều qua Cửa 3. Cửa 2 về context dài chưa được đo.

Q8_0 so với chính mốc Q8_0 có KLD gần 0 và same-top 100%; các số này chưa cho biết sai lệch của Q8_0 so với BF16. Vì thế, kết quả qua gate hiện tại đủ để so sánh hai bản trong phạm vi phép đo đã thực hiện, chưa xác minh điều kiện phân phối theo BF16 của đề.

![Quant ladder](../results/quant.svg)

Nguồn: [quant.json](../results/quant.json).

## 4 · Knee

Sweep dùng tải **open-loop Poisson**: request đến theo lịch riêng, không đợi request trước hoàn tất. Các mức tải dùng cùng seed **22**, **20 request/mức**, prefix chung, `n_predict=32` và `ignore_eos=true`. Theo cách chạy được bàn giao, các slot đều được warm-up trước phép đo. SLO được khai báo là TTFT p95 ≤ **2.0 s**, ITL ≤ **100 ms**.

Nhóm đo 1, 2 và 4 slot. Context tổng lần lượt là 4096, 8192 và 16384, giữ **4096 token cho mỗi slot**. Các đường có 5, 6 và 7 mức tải, tổng cộng **360 request ở 18 mức**, tất cả đều thành công.

| Số slot | Số mức tải | Knee (req/s) | TTFT p95 tại knee (s) | ITL p50 / p95 tại knee (ms) | Hoàn thành tại knee (req/s) | Goodput tại knee (req/s) | Đạt đồng thời hai ngưỡng |
|---|---|---|---|---|---|---|---|
| 1 | 5 | 0.350 | 1.688 | 34.0 / 35.3 | 0.343 | 0.326 | 95% |
| 2 | 6 | 0.476 | 1.472 | 45.7 / 54.6 | 0.461 | 0.438 | 95% |
| 4 | 7 | 0.714 | 1.154 | 61.6 / 86.0 | 0.676 | 0.608 | 90% |

| Rate (req/s) | TTFT p95, np=1 (s) | TTFT p95, np=2 (s) | TTFT p95, np=4 (s) |
|---|---|---|---|
| 0.250 | 1.275 | 0.933 | 0.501 |
| 0.350 | 1.688 | 1.310 | 0.806 |
| 0.476 | 2.156 | 1.472 | 0.902 |
| 0.714 | 3.468 | 2.723 | 1.154 |
| 0.952 | 6.810 | 3.461 | 2.367 |
| 1.190 | — | 5.714 (hàng chờ tăng) | 3.509 |
| 1.428 | — | — | 4.238 (hàng chờ tăng) |

Dấu “—” là mức không chạy do dừng sớm; không có số liệu nội suy. Knee được xác định khi quét rate tăng dần, dừng ở lần vi phạm đầu tiên và loại các mức có lỗi hoặc hàng chờ tăng. ITL được đọc riêng tại điểm chọn vì hàm tính knee tự động chưa dùng ITL làm điều kiện lọc.

Trên Tesla T4, tăng từ 1 lên 4 slot nâng knee từ **0.350 lên 0.714 req/s**, đồng thời ITL p50 tại các knee tăng từ **34.0 lên 61.6 ms**. Bốn slot cho knee cao nhất trong các cấu hình đã đo. Ở rate tiếp theo **0.952 req/s**, TTFT p95 của 4 slot tăng lên **2.367 s**, ITL p95 **100.6 ms**, nên mức này vượt các ngưỡng đã khai báo dù goodput cao hơn.

Bộ bàn giao Task 4 chưa ghi dự đoán số slot trước khi đo. Nhóm ghi nhận kết quả so sánh thực tế và không kết luận dự đoán ban đầu đúng hay sai.

![Knee](../results/sweep.svg)

Nguồn: [sweep.json](../results/sweep.json).

## Giới hạn

**Mốc chất lượng thay đổi.** KLD dùng Q8_0 thay BF16 vì thiếu file base logits của giảng viên. Giá trị KLD, same-top và kết quả qua gate chỉ có ý nghĩa so với Q8_0. Muốn xác minh theo yêu cầu gốc cần đo lại bằng base logits BF16 đúng model, văn bản và context. Khuyến nghị trong báo cáo được giới hạn ở phép so sánh đã thực hiện.

**Môi trường và thông tin tái lập.** Task 1–2 và Task 3–4 dùng hai máy, hai bản llama.cpp khác nhau, nên tốc độ tuyệt đối giữa các phần không thể so trực tiếp. RAM hệ thống và tên CPU thương mại của máy Hùng chưa được ghi; GPU/backend Task 2 dựa vào phần bàn giao. Bộ kết quả chưa lưu đầy đủ cờ offload, tải nền và điều kiện nhiệt. Việc rà số ở báo cáo dựa trên JSON, không phải chạy lại model hoặc đối chiếu toàn bộ log gốc.

**Phạm vi dữ liệu.** Tập KLD chỉ có 8 chunk × 512 token; 30 câu LogiX tổng hợp chưa đại diện đầy đủ cho tác vụ vận hành thực tế. Một câu trong tập Việt tương đương khoảng 3.33 điểm phần trăm. Task 1 có tính lý thuyết cho năm config nhưng chỉ đối chiếu server trên Qwen3-8B.

**Mẫu tải và cache.** Mỗi mức tải có 20 request, nên p95 nearest-rank là giá trị thứ 19 theo thứ tự tăng dần. Một lượt sweep ngắn với prefix chung đã warm-up chưa đại diện cho tải dài hạn, cold start, prefix riêng hay câu trả lời dài. Task 2 chỉ sinh 8 token mỗi lượt. Lượt ghi nhận đầu tiên của A có TTFT khoảng 840 ms, cao hơn trung vị 96 ms; nhóm giữ nguyên điểm đo và chưa có bằng chứng để quy nguyên nhân.

**Cách hiểu ITL và goodput.** ITL p50/p95 là phân vị của ITL trung bình từng request, chưa phải phân vị của mọi khoảng token riêng lẻ. Goodput kiểm tra TTFT và ITL trung bình theo từng request; ở knee 4 slot có 18/20 request đạt đồng thời hai ngưỡng. JSON sweep không lưu ITL và số token đầu ra thực tế của từng request, nên chưa thể tính lại độc lập toàn bộ ITL, goodput và token throughput từ dữ liệu raw đã bàn giao.

**Context dài chưa được kiểm tra.** Cửa 2 chưa đo needle-in-a-haystack. Context tổng 16384 ở 4 slot vẫn chỉ là 4096 mỗi slot, chưa chứng minh khả năng xử lý một prompt 16k hoặc 32k.

**Ghi nhận trước phép đo.** Dự đoán Task 2 có trong phần bàn giao nhưng chưa có ghi chú riêng có thời điểm; dự đoán Task 4 chưa được lưu. Thời điểm sửa gate được ghi trong JSON, còn field này không chứa múi giờ và chưa có bằng chứng lịch sử độc lập; SLO có trong cấu hình sweep nhưng chưa có bản ghi riêng về thời điểm chốt. Báo cáo giữ đúng phạm vi thông tin hiện có.
