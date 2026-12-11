# Yusei — Cold-Start Active Learning trên BDD100K (`CB-Strat-QBC-Div` + `RF-DETR-M`)

[![Open Validate 100% in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/06_validate_100pct_colab.ipynb) **Kiểm chứng Paired Bootstrap 1.000× (`06_validate_100pct_colab.ipynb`)** · [![Open Resume Train in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/05_resume_train_colab.ipynb) **Train tiếp theo từng chặng (`05_resume_train_colab.ipynb`)** · [![Open All-in-One in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/00_all_in_one_colab.ipynb) **All-in-One (`00_all_in_one_colab.ipynb`)**

> **Tác giả / Tài khoản GitHub:** `Yusei1708` · **Repo Public (`main`):** [`Yusei1708/ai20k-hardsel-optimal`](https://github.com/Yusei1708/ai20k-hardsel-optimal) (**không cần GitHub token** khi chạy Colab) · **Bản tóm tắt riêng:** [`yusei.md`](yusei.md)
> **Bài toán:** Cold-Start Active Learning trên **BDD100K** (10 lớp vật thể) — chọn **10.000 ảnh** từ **70.000 ảnh chưa nhãn `U`** (tuyệt đối không đọc nhãn GT khi chọn) sao cho huấn luyện model downstream **`RF-DETR-M @ 576px`** đạt `mAP@[.5:.95]` cao nhất trên tập **Test `T` (7.943 ảnh)**.

---

## 1. Tóm tắt Kết quả Chính thức (20/20 Epoch)

| Chỉ số đánh giá | `RND@10k` (TB 3 seed) | `CMT-DIV@10k` (v2 tốt nhất / TB) | **`CB-Strat-QBC-Div@10k` (Yusei)** | Vượt trội của phương pháp mới |
|---|---:|---:|---:|---|
| **Test `T` `mAP@[.5:.95]` (10 lớp)** | `0,2755` | `0,2812` / `0,2799` | **`0,2860`** | **`+1,05 pp`** (`+3,82%`) vs RND · **`+0,48 pp`** vs CMT-DIV-s0 |
| **Val `V` EMA đỉnh (`eval_max_dets=500`)** | `0,2966` (`RND-s0`) | — | **`0,3220`** (epoch 17) | **`+2,54 pp`** (`+8,56%` tương đối) |
| **Tỷ lệ ảnh ban đêm** *(đích `T = 39,33%`)* | `40,48%` | `18,75%` *(lệch miền nặng)* | **`38,70%`** | Khớp sát phân phối tập Test `T` (`-0,63 pp`) |
| **Tổng số box GT phải gán nhãn** | `183.379` | `237.558` | **`223.014`** | **Giảm `-6,12%`** (`-14.544` box) so với `CMT-DIV` |
| **Số lượng lớp hiếm (`rider` / `bicycle` / `motorcycle` / `train`)** | `640` / `1.022` / `404` / `19,3` | `1.305` / `2.094` / `835` / `21` | **`1.920` / `3.016` / `1.098` / `39`** | Gấp **`2,0× – 3,0×`** `RND` · **`+31%` đến `+86%`** vs `CMT-DIV` |

---

## 2. Cách làm — Thiết kế Phương pháp `CB-Strat-QBC-Div` (v3)

### 2.1. Phân tích nhược điểm của phương pháp v2 (`CMT-DIV`)
Khi phân tích các bộ ảnh của v2 (`data/splits/selections/stats.csv`), có 2 nút thắt rõ rệt:
1. **Sụt giảm nghiêm trọng ảnh ban đêm:** Ủy ban detector pretrain phát hiện ít box ở cảnh tối nên đánh giá thấp bất đồng ban đêm — kết quả `CMT-DIV@10k` chỉ còn **`18,75%` ảnh đêm** (tụt hơn một nửa so với mức thực tế **`39,33%`** của `T`).
2. **Dư thừa lớp phổ biến & thiếu lớp hiếm:** Trọng số phẳng khiến điểm bất đồng bị chi phối bởi xe con (`car`: `126.059` box), trong khi các lớp dễ lỗi như `rider`, `motorcycle`, `bicycle`, `train` ít hơn đáng kể.

### 2.2. Kiến trúc 5 thành phần của `CB-Strat-QBC-Div` (hoàn toàn không dùng nhãn GT)
1. **Ủy ban đa kiến trúc + Count Matching (`scripts/11_predict.py`, `src/hardsel/models/yoloworld_adapter.py`, `configs/models/c4_yoloworld_l.yaml`):**
   - Kết hợp detector open-vocabulary **`YOLO-World-L` (`c4_yoloworld_l`)** (prompt trực tiếp 10 lớp BDD100K, chạy cả 2 view `orig` + `hflip`) và anchor-free **`YOLOX-m` (`c2_yolox`)**, chuẩn hoá đường cong tin cậy giữa các thành viên qua Quantile / Count Matching.
2. **Chấm điểm bất đồng cân bằng theo lớp hiếm (`src/hardsel/scoring/advanced.py`, `scripts/21_score_v3.py`):**
   - Tự ước lượng tần suất dự đoán không nhãn trên toàn kho `U` để gán trọng số nghịch đảo tần suất (kẹp trong `[1,0; 5,0]`, chuẩn hoá theo `car = 1,0`):
     `car=1,00`, `traffic light=3,05`, `traffic sign=3,16`, `pedestrian=3,25`, `truck=3,55`, `rider=3,74`, `bus=5,00`, `train=5,00`, `motorcycle=5,00`, `bicycle=5,00`.
3. **Tín hiệu TTA không cần thêm model (`orig` vs `hflip`):**
   - Ghép hộp dự đoán của `c4_yoloworld_l` giữa ảnh gốc và ảnh lật ngang để đo độ bất ổn vị trí & nhãn cục bộ (`s_tta`) tại vùng mờ, khuất, ban đêm.
4. **Phân tầng sáng / tối tự động không dùng metadata nhãn (`U_lighting_v3.parquet`):**
   - Ước lượng trực tiếp độ sáng/tương phản từng ảnh (hỗ trợ cả tùy chọn zero-shot CLIP lighting trong `scripts/cloud/colab/colab_utils.py`), phân bổ quota theo phân phối sáng/tối tự nhiên của `U` (~`38–40%` ban đêm) để **triệt tiêu lệch miền ngày/đêm** khi chọn.
5. **Đa dạng hoá theo cụm embedding `DINOv2 ViT-S/14` & Khử trùng lặp (`src/hardsel/selection/stratified.py`, `scripts/31_select_v3.py`):**
   - Trích embedding 384 chiều bằng `dinov2_vits14` (`scripts/13_embed.py`), chuẩn hoá tín hiệu từng tầng độc lập, lọc ứng viên điểm cao trong mỗi tầng rồi chọn đại diện phân bổ đều trên các cụm `k-means`, kết hợp cấm chọn trùng cặp ảnh có `pHash Hamming ≤ 4`.
   - Khoá SHA-256 trước khi huấn luyện tại [`data/splits/selections_v3/manifest.json`](data/splits/selections_v3/manifest.json) (`cb-strat-qbc-div_10000` & `cb-qbc-div-mildnight_10000`).

---

## 3. Quy trình Thực hiện & Hạ tầng Google Colab Đã xây dựng

Toàn bộ phần chạy GPU được đóng gói thành các notebook 1-click không cần GitHub token tại `notebooks/`, chạy bền bỉ trên **Google Colab Free T4 (`14,56 GB VRAM`)**:

- **Tách 2 môi trường độc lập (`/content/.venvs/select` và `/content/.venvs/rfdetr`):**
  - Giải quyết xung đột phiên bản giữa `ultralytics` / `open-clip-torch` / `transformers` (Bước 2) và `rfdetr[train]` (Bước 3) trên Colab Python `3.13.18` + `torch 2.14.1+cu130` bằng `uv venv --seed --no-managed-python --system-site-packages` và `pip install --upgrade-strategy only-if-needed`.
- **Tải checkpoint & ghi cache an toàn tuyệt đối (`src/hardsel/models/common.py`, `src/hardsel/data/predictions.py`):**
  - `download_verified_checkpoint(...)`: tải vào SSD `/tmp` có timeout & retry nối tiếp `Range`, kiểm tra đúng dung lượng byte (`yolox_m.pth = 203.114.461`, `dfine_m_obj2coco.pth = 79.117.378`) và `zipfile.is_zipfile(...)`, tự động xoá & tải lại file hỏng trên Drive trước khi copy atomic sang Drive.
  - `is_valid_parquet(...)`: kiểm tra metadata PAR1 & sidecar `.images.txt` trước khi skip cache.
- **Chia chặng nối tiếp qua nhiều phiên & Shared Drive (`MAX_EPOCHS_THIS_SESSION = 5`):**
  - Hỗ trợ cờ `--max-session-epochs` và `--out-dir` trong [`scripts/10_train.py`](scripts/10_train.py) + [`src/hardsel/models/rfdetr_adapter.py`](src/hardsel/models/rfdetr_adapter.py), dừng sạch sau mỗi 5 epoch với mã thoát `42`, ghi `status: "paused"` trong `RunContext` ([`src/hardsel/utils/run.py`](src/hardsel/utils/run.py)), tự dọn periodic checkpoint cũ (`prune_old_periodic_ckpts`) và **giữ nguyên lịch `EPOCHS = 20, LR_DROP = 15`** không bị sai lệch LR schedule.
  - Ngăn chặn skip nhầm phiên dở dang bằng `is_train_run_complete(...)` và `is_eval_cache_fresh(...)` trong [`scripts/cloud/colab/colab_utils.py`](scripts/cloud/colab/colab_utils.py).

### Diễn biến 5 chặng Train thực tế trên Colab Tesla T4 (`cb-strat-qbc-div_10000`, `seed=0`)

| Chặng | Run ID | Epoch | Trạng thái | Kết quả ghi nhận |
|---|---|---|---|---|
| 1 | `20261210-113520_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | 1 → 2 | Ngắt kết nối | Val EMA ep 0 = `0,2764`, ep 1 = `0,2868` |
| 2 | `20261210-134153_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | 3 → 7 | `paused 7/20ep` | Best EMA `0,3059` (ep 5) · 5.880,2 s |
| 3 | `20261210-152838_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | 8 → 12 | `paused 12/20ep` | Best EMA `0,3104` (ep 9) · 5.799,3 s |
| 4 | `20261210-170903_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | 13 → 15 | Ngắt cuối ep 15 | Best EMA `0,3201` (ep 14) |
| 5 | `20261211-011947_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | 16 → 20 | **`ok` (20/20)** | **Best EMA `0,3220` (ep 17)** · `eval_V = 0,2882` · 5.665,2 s |
| Eval `T` | `20261211-025419_predict_ds_rfdetr_m-T-orig-colab-s0-cb-strat-qbc-div_10000` | — | **`ok`** | **Test `T` `mAP = 0,2860`**, `AP50 = 0,5142` · 136,3 s |

---

## 4. Thông số kỹ thuật Model Downstream (`RF-DETR-M @ 576px`)

| Hạng mục | Thông số chính thức (`trainer_training_config.json` & `metrics.json`) |
|---|---|
| Kiến trúc | `RFDETRMedium` (`LWDETR`, Apache-2.0, `rfdetr 1.13.1`) |
| Backbone | `dinov2_windowed_small` (`patch_size = 16`, `num_windows = 2`, feature levels `[3, 6, 9, 12]`, `projector_scale = ["P4"]`) |
| Decoder & Detection Head | `4` layers (`hidden_dim = 256`, `dim_feedforward = 2048`, `sa_nheads = 8`, `ca_nheads = 16`, `dec_n_points = 2`), Two-stage, `300` queries, `group_detr = 13`, `ia_bce_loss = True`, `10` lớp |
| Số tham số & Trọng lượng | **`33,4 M`** trainable params (`~133,6 MB` FP32) |
| Độ phân giải đầu vào | **`576 × 576`** (`square_resize_div_64 = True`, `multi_scale = "per-batch"`, `expanded_scales = True`) |
| Optimizer & LR | `AdamW` (`fused = True`), `lr = 1e-4`, `lr_encoder = 1,5e-4`, `lr_vit_layer_decay = 0,8`, `lr_component_decay = 0,7`, `weight_decay = 1e-4`, `clip_max_norm = 0,1` |
| Lịch huấn luyện | **`20` epochs** (`12.500` steps), Step LR `lr_drop = 15` (`×0,1` từ epoch 16), `batch_size = 4 × grad_accum = 4` = **effective batch `16`**, AMP FP16, `seed = 0` |
| EMA & Inference | `use_ema = True` (`ema_decay = 0,993`, `ema_tau = 100`), `t_low = 0,05`, `top_n = 300` |
| Tài nguyên & Tốc độ (Tesla T4) | VRAM train tối đa **`4,13 GB`** · VRAM eval **`0,84 GB`** · Tốc độ suy luận **`58,26 img/s` (`17,0 ms/ảnh`)** |

---

## 5. Bảng So sánh Chi tiết & Biểu đồ

### 5.1. Trên Test `T` (7.943 ảnh, 10 lớp) — Tất cả cùng model `RF-DETR-M @ 576px`, 20/20 epoch

| Phương pháp / Run | `mAP@[.5:.95]` | `AP50` | `AP75` | `AP_small` | Chênh tuyệt đối vs `RND` TB | Tăng tương đối vs `RND` TB | Tổng box GT |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RND-s0` | `0,2763` | — | — | — | `+0,08 pp` | `+0,29%` | `182.366` |
| `RND-s1` | `0,2748` | — | — | — | `-0,07 pp` | `-0,25%` | `183.836` |
| `RND-s2` | `0,2755` | — | — | — | `0,00 pp` | `0,00%` | `183.934` |
| `RND` TB (3 seed) | **`0,2755`** | — | — | — | gốc | gốc | `183.379` |
| `CMT-DIV-s1` | `0,2785` | — | — | — | `+0,30 pp` | `+1,09%` | `237.558` |
| `CMT-DIV-s0` *(tốt nhất v2)* | **`0,2812`** | — | — | — | `+0,57 pp` | `+2,07%` | `237.558` |
| `CMT-DIV` TB (2 seed) | **`0,2799`** | — | — | — | `+0,44 pp` | `+1,60%` | `237.558` |
| **`CB-Strat-QBC-Div` (Yusei)** | **`0,2860`** | **`0,5142`** | **`0,2652`** | **`0,0971`** | **`+1,05 pp`** | **`+3,82%`** | **`223.014` (`-6,12%`)** |

- Hiệu quả Active Learning (mức kéo vượt `RND` TB): phương pháp mới đạt **`+1,05 pp`**, cao gấp **`~2,4×`** so với `CMT-DIV` TB (`+0,44 pp`) và **`~1,85×`** so với `CMT-DIV-s0` (`+0,57 pp`).
- Biên độ vượt `RND` TB (`+1,05 pp`) gấp **~14 lần** độ lệch chuẩn giữa 3 seed `RND` (`~0,075 pp`).

![So sánh mAP trên Test T](docs/analysis/v3_eval/test_t_comparison.png)

### 5.2. Chi tiết AP từng lớp trên Test `T` & Đường cong 20 Epoch

| Lớp | Test `T` Epoch 2/20 | **Test `T` Final 20/20 ep** | Tiến bộ (`Ep 2 → 20`) | Val `V` (`eval_V`, 2.018 ảnh) |
|---|---:|---:|---:|---:|
| `pedestrian` | `0,2840` | **`0,2972`** | `+1,32 pp` | `0,2908` |
| `rider` | `0,2346` | **`0,2458`** | `+1,12 pp` | `0,2044` |
| `car` | `0,4327` | **`0,4483`** | `+1,56 pp` | `0,4549` |
| `truck` | `0,3733` | **`0,3994`** | `+2,61 pp` | `0,3896` |
| `bus` | `0,3998` | **`0,4140`** | `+1,42 pp` | `0,4385` |
| `train` | `0,0000` | **`0,0001`** | `+0,01 pp` | `0,0375` |
| `motorcycle` | `0,2111` | **`0,2381`** | `+2,70 pp` | `0,2460` |
| `bicycle` | `0,2261` | **`0,2473`** | `+2,12 pp` | `0,2533` |
| `traffic light` | `0,2037` | **`0,2269`** | `+2,32 pp` | `0,2242` |
| `traffic sign` | `0,3199` | **`0,3431`** | `+2,32 pp` | `0,3425` |
| **Mean (`mAP@[.5:.95]`)** | `0,2685` | **`0,2860`** | **`+1,75 pp`** | `0,2882` |

![Per-class AP trên Test T](docs/analysis/v3_eval/per_class_ap_T.png)

![Đường cong huấn luyện 20 epoch](docs/analysis/v3_eval/training_curve_20ep.png)

---

## 6. Cấu trúc File Mới / Cập nhật & Kiểm thử Tự động

| Nhóm | File chính | Vai trò |
|---|---|---|
| Chọn ảnh & Chấm điểm v3 | [`src/hardsel/scoring/advanced.py`](src/hardsel/scoring/advanced.py), [`src/hardsel/selection/stratified.py`](src/hardsel/selection/stratified.py), [`scripts/21_score_v3.py`](scripts/21_score_v3.py), [`scripts/31_select_v3.py`](scripts/31_select_v3.py) | Chấm điểm bất đồng cân bằng lớp hiếm + TTA + phân tầng sáng/tối + chọn cụm DINOv2 |
| Adapter & Safe Checkpoint | [`src/hardsel/models/yoloworld_adapter.py`](src/hardsel/models/yoloworld_adapter.py), [`src/hardsel/models/common.py`](src/hardsel/models/common.py), [`src/hardsel/models/rfdetr_adapter.py`](src/hardsel/models/rfdetr_adapter.py) | Tích hợp YOLO-World-L, tải checkpoint kiểm tra byte+ZIP, tạm dừng theo chặng `MAX_EPOCHS_THIS_SESSION` |
| Đánh giá Thống kê | [`scripts/40_compare_eval.py`](scripts/40_compare_eval.py) | Exact COCOeval Paired Bootstrap 1.000× (nhanh gấp ~12×), `p(Δ≤0)`, `Night 95% CI`, vẽ biểu đồ lát cắt |
| Google Colab Pipeline | [`scripts/cloud/colab/colab_utils.py`](scripts/cloud/colab/colab_utils.py), [`notebooks/`](notebooks/), [`README_COLAB.md`](README_COLAB.md) | 1-click zero-token Colab, chia chặng 5 epoch, Shared Drive Editor check, xuất bundle zip |
| Dữ liệu & Báo cáo | [`data/splits/selections_v3/`](data/splits/selections_v3/), [`docs/analysis/REPORT_v3.md`](docs/analysis/REPORT_v3.md), [`docs/analysis/v3_eval/`](docs/analysis/v3_eval/), [`yusei.md`](yusei.md) | 2 bộ danh sách 10k ảnh khoá SHA-256, báo cáo đầy đủ & 3 biểu đồ PNG |
| Unit Tests | [`tests/test_v3_pipeline.py`](tests/test_v3_pipeline.py) | **`pytest tests/ -v` → 57 passed, 1 skipped** (`test_kmeans_top_div_runs` bỏ qua khi chạy trên venv CPU) |

---

## 7. Link Colab 1-Click Công khai & Bước Mở rộng (100% Thống kê)

| Notebook | Mục đích | Mở ngay trên Google Colab (không cần token) |
|---|---|---|
| [`00_all_in_one_colab.ipynb`](notebooks/00_all_in_one_colab.ipynb) | Chạy trọn gói từ đầu Bước 1 → Bước 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/00_all_in_one_colab.ipynb) |
| [`05_resume_train_colab.ipynb`](notebooks/05_resume_train_colab.ipynb) | Resume train tiếp theo chặng 5 epoch (Shared Drive friendly) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/05_resume_train_colab.ipynb) |
| [`06_validate_100pct_colab.ipynb`](notebooks/06_validate_100pct_colab.ipynb) | Train đối chứng `RND-s0` / `Seed 1` & chạy **Paired Bootstrap 1.000×** + lát cắt `Night / Rare / Small` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/06_validate_100pct_colab.ipynb) |

- Nếu muốn bổ sung kiểm định **Paired Bootstrap 1.000×**, **`p`-value** và **95% CI cho lát cắt Ban đêm (`Night`)** lên báo cáo cuối, chỉ cần mở [`06_validate_100pct_colab.ipynb`](https://colab.research.google.com/github/Yusei1708/ai20k-hardsel-optimal/blob/main/notebooks/06_validate_100pct_colab.ipynb) với mặc định `TASK_MODE = "1_train_rnd_s0_and_bootstrap"` và gửi lại `yusei_results_100pct_bootstrap.zip` khi hoàn tất.
