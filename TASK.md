# LAB 22 · Phân công công việc song song (Tối ưu cho 1 máy Kaggle GPU + 2 thành viên)

> Thiết kế để **Bạn (Kaggle GPU)** chạy **1 mạch duy nhất** toàn bộ các phần nặng GPU mà **không phải đợi ai**, đồng thời **2 thành viên còn lại** làm song song hoàn toàn các phần còn lại với **0 merge conflict**.

---

## 0. Thông tin nhóm

*(Không cần file `TEAM.md` riêng — thông tin này sẽ đưa vào dòng đầu của `submission/REPORT.md` khi ghép bài.)*

| Vai trò | Họ tên / GitHub | Nhánh Git | Môi trường chạy |
|---|---|---|---|
| **Thành viên 1 (Dev 1 · Kaggle GPU)** | `Nguyễn Đình Vũ Hải` | `feat/kaggle-quant-sweep` | Kaggle GPU (`T4` / `P100`, 15–16 GB VRAM) |
| **Thành viên 2 (Dev 2 · KV & Prompt)** | `Vũ Tiến Hùng` · MSSV `2A202603882` | `feat/dev2-kv-prompt` | Laptop hoặc Kaggle |
| **Thành viên 3 (Dev 3 · Report & QA)** | `Nguyễn Đình Minh` | `feat/dev3-report-qa` | Bất kỳ laptop nào (không cần GPU) |

Thông tin học viên Dev 2: lớp `L3B` · group `G08` · nhóm học viên `T062 — arXiv`.

---

## 1. Bước 0 · Chốt Contract trên `main` (5 phút trước khi chạy)

Commit lên `main` **trước khi chạy bất kỳ lệnh đo nào**:

1. **Model Tier chung:** `Qwen3-8B` (`--tier 16gb`) *(nếu Dev 2 dùng máy 8 GB cho Task 1+2 thì ghi rõ trong mục `Giới hạn` của báo cáo, hoặc Dev 2 cũng chạy trên Kaggle T4 để đồng nhất 100%)*.
2. **SLO chốt trước cho Task 4:** `TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms` (`0.1 s`).
3. **Điền & commit `submission/gate.json` lên `main` TRƯỚC khi chạy Task 3** (`verify.py` kiểm tra thời gian sửa `gate.json` phải sớm hơn thời gian tạo `results/quant.json`):
   ```json
   {
     "max_mean_kld": 0.05,
     "min_same_top_pct": 90,
     "max_vi_drop_pts": 5,
     "why": "Giữ sai lệch phân phối thấp (KLD ≤ 0.05, trùng top-1 ≥ 90%) và điểm tác vụ tiếng Việt không giảm quá 5 điểm %."
   }
   ```
4. **Quy tắc File Ownership (Zero Conflict):**
   - Không ai sửa `servekit/`, `steps/`, `verify.py`, hay `submission/REPORT.md` trên nhánh feature.
   - Mỗi người chỉ tạo file trong phạm vi của mình (viết nháp báo cáo vào `submission/drafts/`).
   - Không commit `models/`, `*.gguf`, `*.kld`, `results/logs/`.

---

## 2. Phân công chi tiết cho 3 người (Song song 100%)

### Phần của Bạn (Dev 1 · Chạy 1 mạch trên Kaggle GPU) — Task 3 + Task 4

- **Tại sao gom Task 3 + Task 4 cho bạn chạy 1 lần trên Kaggle?**
  - Chỉ cần tải `Qwen3-8B` (`Q4_K_M` + `Q8_0` + `.kld`, ~14.3 GB) **đúng 1 lần**.
  - Chạy Task 3 xong biết ngay bản quant nào **QUA gate**, rồi chạy luôn Task 4 trên bản đó (hoặc chạy `Q4_K_M` rồi chạy thêm `Q8_0` nếu `Q4_K_M` trượt gate) — **không bị lệch phần cứng và không phải đợi ai**.
- **Nhánh Git:** `git checkout -b feat/kaggle-quant-sweep`
- **File được phép tạo/sửa:**
  - `results/quant.json`, `results/quant.svg`
  - `results/sweep.json`, `results/sweep.svg`
  - `submission/drafts/part_3_4.md`
- **Kịch bản chạy 1 mạch trên Kaggle Notebook (chọn Accelerator: `GPU T4 x2` hoặc `GPU P100`, bật Internet):**
  ```bash
  # 1. Cố định 1 GPU sạch & đặt model vào /tmp để không đầy /kaggle/working (giới hạn 20 GB)
  export CUDA_VISIBLE_DEVICES=0
  export N22_MODELS=/tmp/models

  # 2. Build llama.cpp có CUDA (mất ~3–5 phút)
  git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
  cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF
  cmake --build /tmp/llama.cpp/build --config Release -j $(nproc) --target llama-server llama-bench llama-perplexity
  export LLAMA_BIN_DIR=/tmp/llama.cpp/build/bin

  # 3. Tải model Qwen3-8B (Q4_K_M + Q8_0) và đặt file base logits .kld (GV phát) vào /tmp/models/
  python tools/get_models.py --tier 16gb
  # Copy hoặc tải file Qwen3-8B-base.kld vào /tmp/models/Qwen3-8B-base.kld

  # 4. Chạy Task 3: Quant ladder + Gate (đảm bảo submission/gate.json đã điền trước bước này!)
  python steps/3_quant.py \
    --models $N22_MODELS/Qwen3-8B-Q4_K_M.gguf $N22_MODELS/Qwen3-8B-Q8_0.gguf \
    --kld-base $N22_MODELS/Qwen3-8B-base.kld \
    --repeats 5

  # 5. Chạy Task 4: Open-loop sweep (chọn bản QUA gate từ bước 4; mặc định Q4_K_M, nếu Q4_K_M trượt gate thì đổi sang Q8_0)
  python steps/4_sweep.py \
    --model $N22_MODELS/Qwen3-8B-Q4_K_M.gguf \
    --np 1 2 4 \
    --slo-ttft 2.0 --slo-itl 0.1
  ```
- **Viết nháp vào `submission/drafts/part_3_4.md`:**
  - Mục `## 3 · Quant ladder và gate`: bảng GiB, `tg128 ± std`, `pp512`, `mean KLD`, `same-top %`, điểm VN `/30`, QUA/TRƯỢT gate; nhận xét quant tăng tốc decode vs prefill.
  - Mục `## 4 · Knee`: `p95 TTFT` theo rate cho từng `-np`, `knee_rate`, độ tăng `ITL` khi thêm slot, so sánh với dự đoán trước khi đo.
- **Definition of Done:**
  - `python verify.py` báo **PASS** toàn bộ các mục `3 · ...` và `4 · ...`.
  - Tải về (hoặc `git push` từ Kaggle) 5 file: `results/quant.json`, `results/quant.svg`, `results/sweep.json`, `results/sweep.svg`, `submission/drafts/part_3_4.md`.

---

### Thành viên 2 (Dev 2 · KV Calculator + Thứ tự Prompt) — Task 1 + Task 2

- **Nhánh Git:** `git checkout -b feat/dev2-kv-prompt`
- **File được phép tạo/sửa:**
  - `results/kv.json`
  - `results/prompt_order.json`, `results/prompt_order.svg`
  - `submission/drafts/part_1_2.md`
- **Các bước thực hiện (độc lập 100%, chỉ cần 1 file `Q4_K_M` và `-np 1`):**
  1. **Chạy Task 1 (KV calculator & đối chiếu `llama-server`):**
     ```bash
     python steps/1_kv.py --model models/Qwen3-8B-Q4_K_M.gguf --config data/configs/Qwen3-8B.json --cache-types f16 q8_0
     ```
     *(Nếu dùng máy 8 GB RAM: dùng `--tier 8gb` với `Qwen3-1.7B-Q4_K_M.gguf` và `data/configs/Qwen3-1.7B.json`, ghi rõ trong nháp báo cáo.)*
  2. **Chạy Task 2 (Thứ tự prompt — 20 lượt × 3 biến thể, kèm `--trim-demo` nếu kịp):**
     ```bash
     python steps/2_prompt_order.py --model models/Qwen3-8B-Q4_K_M.gguf --turns 20 --trim-demo
     ```
  3. **Viết nháp vào `submission/drafts/part_1_2.md`:**
     - Mục `## 1 · KV calculator`: công thức `bytes/token`, bảng ≥ 3 config Qwen3, đối chiếu số server báo ở cùng `-c`, giải thích độ lệch (≤ 2%).
     - Mục `## 2 · Thứ tự prompt`: dự đoán trước khi đo, TTFT trung vị và `cache_n`/`prompt_n` của `A`, `B (reuse 0)`, `B (reuse 256)`, kết luận khớp hay trái dự đoán.
- **Definition of Done:**
  - `python verify.py` báo **PASS** toàn bộ các mục `1 · ...` và `2 · ...`.
  - Push nhánh `feat/dev2-kv-prompt` và tạo PR vào `main`.

---

### Thành viên 3 (Dev 3 · Report Architect, QA & Tích hợp cuối)

- **Nhánh Git:** `git checkout -b feat/dev3-report-qa`
- **File được phép tạo/sửa (giai đoạn song song):**
  - `submission/drafts/part_0_limits.md`
  - *(Giai đoạn tích hợp cuối mới sửa trực tiếp `submission/REPORT.md`)*
- **Các bước thực hiện ngay từ giờ đầu tiên (không cần chờ Dev 1 hay Dev 2):**
  1. **Kiểm tra bộ test & chuẩn hóa Bước 0:**
     - Chạy `python -m pytest -q tests` xác nhận 40/40 test pass.
     - Đảm bảo `submission/gate.json` đã được chốt và commit lên `main` đúng format.
     - Đọc kỹ `RUBRIC.md` và `reference/REPORT-example.md` để chuẩn bị checklist chấm điểm cho cả nhóm.
  2. **Soạn sẵn khung `submission/drafts/part_0_limits.md` gồm:**
     - Dòng header chuẩn (Nhóm, cấu hình máy từng task, phiên bản `llama.cpp`, ngày đo).
     - Khung bảng `## Khuyến nghị` (sẵn sàng điền số liệu từ `quant.json` và `sweep.json`).
     - Mục `## Giới hạn` đầy đủ theo `RUBRIC.md`: nói rõ sự khác biệt phần cứng giữa Kaggle GPU (Task 3, 4) và máy chạy Task 1, 2 (nếu khác nhau), số request mỗi mức rate (`n=20`), tập KLD nhỏ, 30 câu tiếng Việt, chưa đo Cửa 2 (context dài).
  3. **Chủ trì bước tích hợp cuối** (xem Mục 3 bên dưới).
- **Definition of Done:**
  - Hoàn thành khung `submission/drafts/part_0_limits.md` trước khi Dev 1 & Dev 2 merge.
  - Sau khi ghép `submission/REPORT.md`: `python verify.py` đạt **0 FAIL**, mọi con số trong báo cáo khớp 100% với 4 file `results/*.json`.

---

## 3. Kế hoạch tích hợp & Nghiệm thu

1. **Merge 3 PR vào `main` (không conflict):**
   - `feat/kaggle-quant-sweep` (Dev 1 — Bạn)
   - `feat/dev2-kv-prompt` (Dev 2)
   - `feat/dev3-report-qa` (Dev 3)
2. **Dev 3 tạo PR cuối `chore/assemble-report` (Dev 1 & Dev 2 review):**
   - Ghép `part_0_limits.md` + `part_1_2.md` + `part_3_4.md` vào `submission/REPORT.md`.
   - Kiểm tra bảng `Khuyến nghị` đảm bảo bản quant khuyến nghị **QUA gate** (hoặc ghi rõ là trượt nếu cố ý chọn).
   - Xóa sạch ô `[điền ...]` và xóa thư mục tạm `submission/drafts/`.
3. **Chạy kiểm tra nghiệm thu trên `main`:**
   ```bash
   python verify.py   # Bắt buộc 0 FAIL
   git status         # Đảm bảo không có *.gguf, *.kld, results/logs/
   ```
