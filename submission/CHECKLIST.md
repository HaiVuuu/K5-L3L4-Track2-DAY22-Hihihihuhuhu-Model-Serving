# LAB 22 · Kiểm tra bài nộp

Người tổng hợp và kiểm tra: Nguyễn Đình Minh · Ngày: 08/12/2026.

## Kiểm tra tự động

| Nội dung | Kết quả |
|---|---|
| `python -m pytest -q tests` | 41 passed |
| `python verify.py` | 26 PASS · 0 FAIL · 1 INFO; INFO là thí nghiệm trim demo |
| `git diff --check` | Không có lỗi khoảng trắng |
| Liên kết và ảnh trong báo cáo | Các đường dẫn tồn tại; ba SVG có cấu trúc XML hợp lệ |
| Nội dung báo cáo | Đủ các mục, không còn ô trống hoặc ghi chú chờ bổ sung |

Bộ test được chạy với Python 3.13.3 và pytest 9.2.0. Kiểm tra ở bước tổng hợp không chạy lại benchmark model.

## Đối chiếu số liệu

- [x] Tính lại bộ nhớ KV cho 5 config từ `data/configs/`; khớp `kv.json`.
- [x] Đối chiếu hai kiểu cache trên Qwen3-8B ở context 4096: f16 576 MiB, q8_0 306 MiB, lệch 0%.
- [x] Kiểm tra đủ 20 lượt cho từng biến thể A:0, B:0, B:256; cả 60 request đều thành công.
- [x] Tính lại 9 trung vị TTFT, cache_n, prompt_n; khớp JSON và bảng báo cáo. Số trim demo khớp dữ liệu đã bàn giao.
- [x] Tính lại mean và độ lệch chuẩn decode từ 10 mẫu tốc độ; khớp trong sai số làm tròn 0.0001 token/s. Prefill có mean/stddev nhưng không có mẫu riêng để tính lại.
- [x] Chấm lại 60 câu trả lời tiếng Việt theo đáp án và hàm chấm có sẵn; mỗi bản quant đúng 24/30, bằng 80%.
- [x] Kiểm tra ngưỡng trong `gate.json` trùng kết quả; tính lại độ tụt điểm, Cửa 1, Cửa 3 và trạng thái gate.
- [x] Kiểm tra đủ 360 request thành công ở 18 mức tải; tính lại TTFT p95 từng mức từ request raw.
- [x] Tính lại knee của ba đường: 0.350 / 0.476 / 0.714 req/s; khớp JSON và bảng báo cáo.
- [x] Đối chiếu số tại knee 4 slot: TTFT p95 1.154 s, ITL p50/p95 61.6/86.0 ms, goodput 0.608 req/s, tỷ lệ đạt đồng thời 90%.
- [x] Phân biệt goodput tại knee với goodput tối đa 0.628 req/s ở rate 0.952, nơi TTFT p95 vượt SLO.
- [x] Giữ nguyên bốn JSON kết quả, ba SVG, ngưỡng gate và mã nguồn đo/kiểm tra.

## Giới hạn đã ghi trong báo cáo

- [x] KLD dùng Q8_0 thay BF16; trạng thái qua gate chỉ áp dụng với mốc đã dùng, chưa xác minh yêu cầu gốc theo BF16.
- [x] Cửa 2 context dài chưa đo; context tổng 16384 cho 4 slot tương ứng 4096 mỗi slot.
- [x] Hai môi trường và hai phiên bản engine khác nhau; metadata RAM máy Hùng và cờ offload chưa đầy đủ.
- [x] Phân vị ITL tính từ ITL trung bình từng request; hai p95 đạt riêng lẻ không đồng nghĩa 95% request đạt đồng thời hai điều kiện.
- [x] JSON sweep không lưu ITL hoặc số token đầu ra từng request, nên một số thống kê chỉ đối chiếu được theo số đã xuất.
- [x] Ghi rõ hạn chế về số mẫu, cache đã warm-up, thời điểm lưu dự đoán và thời điểm chốt SLO/gate.

Verifier kiểm tra cấu trúc và một số điều kiện số liệu; kết quả 0 FAIL không thay thế việc đánh giá các giới hạn trên. Báo cáo không khẳng định đã đo BF16, context dài hoặc đã được giảng viên chấp nhận ngoại lệ.

## Tệp nộp

- [Báo cáo](REPORT.md) và [ngưỡng gate](gate.json).
- [KV](../results/kv.json).
- [Thứ tự prompt](../results/prompt_order.json) và [biểu đồ](../results/prompt_order.svg).
- [Quant](../results/quant.json) và [biểu đồ](../results/quant.svg).
- [Sweep](../results/sweep.json) và [biểu đồ](../results/sweep.svg).

Các phần bàn giao đã được ghép vào báo cáo chính; thư mục nháp được dọn theo kế hoạch tích hợp trong `TASK.md`.
