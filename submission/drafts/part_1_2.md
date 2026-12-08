## 1 · KV calculator

Công thức cho attention chuẩn: `bytes/token = 2 × layers × kv_heads × head_dim × bytes/element`; hệ số 2 đầu tiên tương ứng với K và V. Với cache f16 (`2 byte/element`), Qwen3-0.6B và 1.7B dùng 114.688 B/token (`28 × 8 × 128 × 2 × 2`), Qwen3-4B và 8B dùng 147.456 B/token (`36 × 8 × 128 × 2 × 2`), còn Qwen3-14B dùng 163.840 B/token (`40 × 8 × 128 × 2 × 2`).

Đối chiếu Qwen3-8B Q4_K_M với `llama.cpp b13070`, cùng `-c 4096`, `-np 1`: cache f16 tính 576,00 MiB và server báo 576,00 MiB; cache q8_0 tính 306,00 MiB và server báo 306,00 MiB. Cả hai lệch 0,00%. Công thức khớp vì Qwen3-8B dùng GQA chuẩn, không có sliding-window attention, MLA hay layer tuyến tính làm thay đổi cách cấp phát KV.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** bố cục A sẽ có TTFT thấp vì system prompt, luật và tool schema ổn định nằm ở đầu nên prefix cache được tái sử dụng; bố cục B sẽ chậm hơn nhiều vì token thời gian thay đổi nằm ở đầu làm mất phần prefix khớp. `--cache-reuse 256` cũng không cứu được B, vì thay đổi một token ở đầu vẫn chặn việc khớp chuỗi token phía sau.

Đo đủ 20 lượt mỗi biến thể, `-np 1`, Qwen3-8B Q4_K_M trên RTX 3050 8 GB qua Vulkan. Kết quả: A (`reuse 0`) có TTFT trung vị **96 ms**, `cache_n` trung vị 2.990 và chỉ tính lại `prompt_n` trung vị 42,5; B (`reuse 0`) có TTFT **2.586 ms**, `cache_n` 14 và phải tính lại 3.018,5 token; B (`reuse 256`) có TTFT **2.571 ms**, `cache_n` 14 và vẫn tính lại 3.018,5 token. Như vậy B chậm hơn A khoảng 27 lần; `--cache-reuse 256` không cứu được B vì token thời gian thay đổi ở đầu chặn prefix match phía sau. Kết quả khớp dự đoán trước khi đo.

Thí nghiệm `--trim-demo` cho thấy đúng trường hợp mà `--cache-reuse` có tác dụng: khi request mới bỏ một đoạn ghi chú đầu thay vì thay token đầu, `reuse 0` chỉ lấy 3 token từ cache, phải tính lại 3.000 token và TTFT 2.563 ms; `reuse 256` lấy lại 3.002 token, chỉ tính 1 token và TTFT giảm còn 192 ms.

![TTFT theo lượt](../../results/prompt_order.svg)
