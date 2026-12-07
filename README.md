# RoBERTa + LoRA trên GLUE & SuperGLUE

Code fine-tune RoBERTa-base và RoBERTa-large bằng LoRA (r=8, gắn vào query/value) trên hai benchmark GLUE và SuperGLUE, dùng transformers + peft và chạy trực tiếp trên máy local có GPU NVIDIA.

## Cấu trúc repo

```text
.
├── src/
│   ├── GLUE/
│   │   ├── roberta_base_GLUE_LoRA.ipynb    # RoBERTa-base (3 seed, mean ± std)
│   │   └── roberta_large_GLUE_LoRA.ipynb   # RoBERTa-large (3 seed, mean ± std)
│   └── SUPERGLUE/
│       ├── roberta_base.ipynb              # RoBERTa-base (8 task SuperGLUE)
│       └── roberta_large.ipynb             # RoBERTa-large (8 task SuperGLUE)
├── outputs/                                # tự tạo khi chạy (bỏ qua trong git)
├── requirements.txt
└── run.sh                                  # chạy notebook qua CLI
```

## Cài đặt

Cần Python 3.10–3.12 và GPU NVIDIA đã cài driver (nên từ 16 GB VRAM trở lên; VRAM thấp hơn thì giảm micro batch).

Clone repo và tạo môi trường ảo:

```bash
git clone https://github.com/ChuongLe279/Roberta-LoRA.git
cd Roberta-LoRA
python -m venv .venv
```

Kích hoạt môi trường:

```bash
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Cài PyTorch bản CUDA **trước** (chọn đúng bản CUDA với driver của máy tại [pytorch.org](https://pytorch.org/get-started/locally/), ví dụ CUDA 12.4):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Sau đó cài các thư viện còn lại:

```bash
pip install -r requirements.txt
```

Kiểm tra nhanh xem PyTorch đã nhận GPU chưa:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Cách chạy

**Chạy bằng Jupyter / VS Code:**

```bash
jupyter lab
```

Mở notebook cần chạy trong src/, chọn kernel của .venv rồi chọn Run All. Nếu dùng VS Code thì mở thẳng file .ipynb và chọn interpreter .venv.

**Chạy bằng CLI (không cần mở trình duyệt):**

```bash
# Linux / macOS / Git Bash
bash run.sh                                        # chạy hết các notebook
bash run.sh src/GLUE/roberta_base_GLUE_LoRA.ipynb  # chạy 1 notebook cụ thể

# Windows (PowerShell)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 src/GLUE/roberta_base_GLUE_LoRA.ipynb
```

Chạy full benchmark khá lâu (đặc biệt là MNLI, QQP, ReCoRD). Nên test trước với 1 task nhỏ bằng cách sửa RUN_TASKS = ["rte"] (và SEEDS = [0] ở notebook GLUE).

## Tuỳ chỉnh & kết quả

Các tham số hay sửa đều nằm ở cell cấu hình đầu mỗi notebook:

| Biến | Notebook | Ý nghĩa |
|---|---|---|
| SEEDS | GLUE | Danh sách seed, mặc định [0, 1, 2] |
| SEED | SuperGLUE | Seed cho lần chạy |
| RUN_TASKS | cả hai | Danh sách task muốn chạy |
| TRANSFER_FROM_MNLI | GLUE | Đặt True để khởi tạo MRPC, RTE, STS-B từ adapter MNLI giống paper |
| MAX_MICRO_BATCH_SHORT, MAX_MICRO_BATCH_LONG | GLUE | Batch tối đa trên mỗi GPU (cho câu <= 128 và 512 token) |
| MICRO_BATCH | SuperGLUE | Batch tối đa trên mỗi GPU |
| PROFILE | SuperGLUE | Chọn notebook_mnli (batch lớn) hoặc paper_table10 |

Giảm micro batch không làm đổi batch hiệu dụng vì code tự tăng gradient accumulation. Độ chính xác cũng được tự chọn: bf16 trên GPU Ampere trở lên (RTX 30xx/40xx, A100...), fp16 trên GPU cũ hơn.

Kết quả, checkpoint, adapter tốt nhất (best_adapter/), file log CSV và biểu đồ đều lưu trong outputs/:
- outputs/glue/{model}/ (kèm per_seed_results.csv, glue_3seed_summary.csv)
- outputs/superglue/{model}/{profile}/seed_{n}_epochs_{e}/ (kèm validation_summary.csv, curves.png)

Checkpoint được lưu sau mỗi epoch. Nếu bị ngắt giữa chừng chỉ cần chạy lại notebook: task đang dở sẽ tự resume từ checkpoint gần nhất, task đã có result.json sẽ được bỏ qua. Muốn train lại từ đầu thì xoá thư mục của task đó trong outputs/.



## Tham khảo

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (ICLR 2022) — https://arxiv.org/abs/2106.09685
