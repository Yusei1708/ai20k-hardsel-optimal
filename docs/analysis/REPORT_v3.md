# Báo cáo Chính thức v3 · `CB-Strat-QBC-Div` vs `RND` & `CMT-DIV` (20/20 Epoch)

> **Repo:** `Yusei1708/ai20k-hardsel-optimal` (`main`) · **Hoàn tất:** `2026-12-11` · **GPU:** `Tesla T4` (`14,56 GB VRAM`)
> **Ủy ban chấm điểm v3:** `c4_yoloworld_l` (`orig` + `hflip`, `35,3` / `31,65 img/s`) + `c2_yolox` (`orig`, `66,93 img/s`), nhúng `DINOv2 ViT-S/14` (`79 img/s`), trọng số lớp ngược tần suất không dùng nhãn GT (`20261210-112455_score_v3_U-v3`).
> **Danh sách 10.000 ảnh chính:** [`data/splits/selections_v3/cb-strat-qbc-div_10000.txt`](../../data/splits/selections_v3/cb-strat-qbc-div_10000.txt) (`sha256: ff8543f71282074f3c928f1c5a2f0e6018e5856ea4f6db4258486fea67725987`).

> [!IMPORTANT]
> **Kết luận chính thức (20/20 epoch):** Khi huấn luyện cùng kiến trúc downstream `RF-DETR-M @ 576px` (effective batch = `16`, `lr_drop = 15`, `seed = 0`), bộ 10.000 ảnh **`CB-Strat-QBC-Div`** đạt **`mAP@[.5:.95] = 0,2860`** trên tập **Test `T` (7.943 ảnh, 10 lớp)**:
> - Vượt **`+1,05 pp`** (`+3,82%` tương đối) so với trung bình 3 seed ngẫu nhiên **`RND@10k`** (`0,2755`).
> - Vượt **`+0,62 pp`** (`+2,21%` tương đối) so với trung bình **`CMT-DIV@10k`** (`0,2799`).
> - Vượt **`+0,48 pp`** (`+1,72%` tương đối) so với bản tốt nhất của v2 (**`CMT-DIV-s0 = 0,2812`**), trong khi **giảm `-6,12%` số box GT phải gán nhãn** (`223.014` vs `237.558`).

---

## 1. Thông số kỹ thuật đầy đủ của Model & Cấu hình Huấn luyện

Trích trực tiếp từ `outputs/runs/20261211-011947_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0/trainer_training_config.json`, `metrics.json`, `run.log` và `20261211-025419_predict_ds_rfdetr_m-T-orig-colab-s0-cb-strat-qbc-div_10000/metrics.json`.

### 1a. Kiến trúc & Siêu tham số Model Downstream

| Hạng mục | Giá trị |
|---|---|
| Kiến trúc / Model | `RFDETRMedium` (`LWDETR`, Apache-2.0, `rfdetr 1.13.1`) |
| Backbone | `dinov2_windowed_small` (`patch_size = 16`, `num_windows = 2`, feature levels `[3, 6, 9, 12]`, `projector_scale = ["P4"]`) |
| Decoder | `4` layers, `hidden_dim = 256`, `dim_feedforward = 2048`, `sa_nheads = 8`, `ca_nheads = 16`, `dec_n_points = 2` |
| Detection head | Two-stage, `num_queries = 300`, `num_select = 300`, `group_detr = 13`, `bbox_reparam = True`, `ia_bce_loss = True`, `10` lớp BDD100K |
| Số tham số | **`33,4 M`** trainable (`33,4 M` total, ~`133,6 MB` kích thước FP32) |
| Độ phân giải đầu vào | **`576 × 576`** (`square_resize_div_64 = True`, `multi_scale = "per-batch"`, `expanded_scales = True`) |
| Huấn luyện & Tối ưu | `AdamW` (`fused = True`), AMP FP16 (`precision 16-mixed`), `lr = 1e-4`, `lr_encoder = 1,5e-4`, `lr_vit_layer_decay = 0,8`, `lr_component_decay = 0,7`, `weight_decay = 1e-4`, `clip_max_norm = 0,1` |
| Lịch LR & Batch | **`20` epochs** (`12.500` steps), Step LR `lr_drop = 15` (giảm `×0,1` sau epoch 15 → `1e-5`), `batch_size = 4 × grad_accum = 4` (**effective batch = `16`**), `seed = 0` |
| EMA & Ngưỡng suy luận | `use_ema = True` (`ema_decay = 0,993`, `ema_tau = 100`), `t_low = 0,05`, `top_n = 300` |
| Phần cứng & Hiệu năng (Tesla T4) | VRAM train tối đa **`4,13 GB`** · VRAM eval **`0,84 GB`** · Tốc độ suy luận **`58,26 img/s` (`17,0 ms/ảnh`)** |

### 1b. Nhật ký 5 chặng resume nối tiếp (bảo toàn lịch `EPOCHS=20, lr_drop=15`)

| Chặng | Run ID | Phạm vi Epoch | Trạng thái | Thời lượng |
|---|---|---|---|---:|
| 1 | `20261210-113520_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | Epoch 1 → 2 | Ngắt kết nối (Best EMA `0,2868`) | ~39 phút |
| 2 | `20261210-134153_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | Epoch 3 → 7 (`+5`) | `paused 7/20ep` (Best EMA `0,3059`) | 5.880,2 s |
| 3 | `20261210-152838_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | Epoch 8 → 12 (`+5`) | `paused 12/20ep` (Best EMA `0,3104`) | 5.799,3 s |
| 4 | `20261210-170903_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | Epoch 13 → 15 | Ngắt cuối chặng (Best EMA `0,3201`) | ~58 phút |
| 5 | `20261211-011947_train_ds_rfdetr_m-cb-strat-qbc-div_10000-colab-s0` | Epoch 16 → 20 | **`ok`** (Best EMA **`0,3220`**, `eval_V = 0,2882`) | 5.665,2 s |

---

## 2. So sánh chất lượng bộ 10.000 ảnh (`CB-Strat-QBC-Div` vs `RND` vs `CMT-DIV` vs `T`)

*(Các chỉ số GT bên dưới chỉ đọc hậu kiểm để đánh giá bộ ảnh, hoàn toàn **không** sử dụng khi chấm điểm & chọn ảnh từ `U`).*

### 2a. Mật độ, điều kiện ánh sáng/thời tiết và chi phí gán nhãn

| Bộ dữ liệu / Phương pháp | Số ảnh | Tổng box GT | GT / ảnh | Ảnh đêm | Mưa / tuyết | Box nhỏ / ảnh | zero_gt |
|---|---:|---:|---:|---:|---:|---:|---:|
| `U` (toàn tập train chưa nhãn) | 70.000 | 1.288.405 | 18,41 | 40,04% | 15,22% | — | — |
| `T` (tập Test đích) | 7.943 | 147.695 | 18,59 | **39,33%** | 15,08% | — | — |
| `RND@10k` (TB `s0–s2`) | 10.000 | 183.379 | 18,34 | 40,48% | 15,08% | 10,11 | 0 |
| `CMT-DIV@10k` (chính v2) | 10.000 | 237.558 | 23,76 | 18,75% | 15,67% | 13,69 | 0 |
| `CMT@10k` | 10.000 | 256.772 | 25,68 | 16,02% | 14,55% | 15,07 | 0 |
| `CNT@10k` | 10.000 | 314.766 | 31,48 | 10,82% | 12,56% | 17,77 | 0 |
| `ENT@10k` | 10.000 | 143.005 | 14,30 | 85,51% | 17,32% | 8,96 | 0 |
| **`CB-Strat-QBC-Div@10k` (chính)** | **10.000** | **223.014** | **22,30** | **38,70%** | **17,06%** | **12,17** | **0** |
| `CB-QBC-Div-MildNight@10k` | 10.000 | 223.771 | 22,38 | 31,83% | 17,41% | 12,15 | 0 |

### 2b. Phân bố 10 lớp vật thể

| Bộ dữ liệu | pedestrian | rider | car | truck | bus | train | motorcycle | bicycle | traffic light | traffic sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RND@10k` (TB `s0–s2`) | 12.613 | 640 | 102.102 | 4.209 | 1.675 | 19,3 | 404 | 1.022 | 26.443 | 34.251 |
| `CMT-DIV@10k` | 22.440 | 1.305 | 126.059 | 7.220 | 2.918 | 21 | 835 | 2.094 | 35.553 | 39.113 |
| **`CB-Strat-QBC-Div@10k`** | **26.073** | **1.920** | **95.890** | **6.110** | **2.866** | **39** | **1.098** | **3.016** | **38.998** | **47.004** |
| Chênh vs `CMT-DIV` | **+16,19%** | **+47,13%** | **-23,93%** | -15,37% | -1,78% | **+85,71%** | **+31,50%** | **+44,03%** | **+9,69%** | **+20,17%** |

---

## 3. Kết quả chính thức trên Test `T` (7.943 ảnh, 10 lớp)

Run đánh giá cuối: `20261211-025419_predict_ds_rfdetr_m-T-orig-colab-s0-cb-strat-qbc-div_10000` (`status: ok`, `987.060` detections = `124,3 dets/ảnh`, `136,3 s`).

### 3a. So sánh tổng hợp với các baseline (cùng model `RF-DETR-M @ 576px`, 20/20 epoch)

| Phương pháp / Run | Trạng thái train | `mAP@[.5:.95]` | `AP50` | `AP75` | `AP_small` | `AP_medium` | `AP_large` | `AR100` | vs `RND` TB | vs `CMT-DIV-s0` | Box GT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RND-s0` | 20/20 ep | 0,2763 | — | — | — | — | — | — | +0,08 pp | -0,49 pp | 182.366 |
| `RND-s1` | 20/20 ep | 0,2748 | — | — | — | — | — | — | -0,07 pp | -0,64 pp | 183.836 |
| `RND-s2` | 20/20 ep | 0,2755 | — | — | — | — | — | — | 0,00 pp | -0,57 pp | 183.934 |
| `RND` TB (3 seed) | 20/20 ep | **0,2755** | — | — | — | — | — | — | gốc | -0,57 pp | 183.379 |
| `CMT-DIV-s1` | 20/20 ep | 0,2785 | — | — | — | — | — | — | +0,30 pp | -0,27 pp | 237.558 |
| `CMT-DIV-s0` (tốt nhất v2) | 20/20 ep | **0,2812** | — | — | — | — | — | — | +0,57 pp | gốc | 237.558 |
| `CMT-DIV` TB (2 seed) | 20/20 ep | **0,2799** | — | — | — | — | — | — | +0,44 pp | -0,13 pp | 237.558 |
| `CB-Strat-QBC-Div` *(tạm)* | 2/20 ep | 0,2685 | 0,4825 | 0,2532 | 0,0841 | 0,3127 | 0,5673 | 0,3580 | -0,70 pp | -1,27 pp | 223.014 |
| **`CB-Strat-QBC-Div` (Chính thức)** | **20/20 ep** | **0,2860** | **0,5142** | **0,2652** | **0,0971** | **0,3330** | **0,5684** | **0,3723** | **`+1,05 pp`** | **`+0,48 pp`** | **223.014** |

![So sánh mAP trên Test T](v3_eval/test_t_comparison.png)

### 3b. Chi tiết AP từng lớp trên Test `T` (và Val `V`)

| Lớp | Test `T` Epoch 2/20 | **Test `T` Final 20/20 ep** | Tiến bộ (`Epoch 2 → 20`) | Val `V` (`eval_V`, 2.018 ảnh) |
|---|---:|---:|---:|---:|
| `pedestrian` | 0,2840 | **0,2972** | +1,32 pp | 0,2908 |
| `rider` | 0,2346 | **0,2458** | +1,12 pp | 0,2044 |
| `car` | 0,4327 | **0,4483** | +1,56 pp | 0,4549 |
| `truck` | 0,3733 | **0,3994** | +2,61 pp | 0,3896 |
| `bus` | 0,3998 | **0,4140** | +1,42 pp | 0,4385 |
| `train` | 0,0000 | **0,0001** | +0,01 pp | 0,0375 |
| `motorcycle` | 0,2111 | **0,2381** | +2,70 pp | 0,2460 |
| `bicycle` | 0,2261 | **0,2473** | +2,12 pp | 0,2533 |
| `traffic light` | 0,2037 | **0,2269** | +2,32 pp | 0,2242 |
| `traffic sign` | 0,3199 | **0,3431** | +2,32 pp | 0,3425 |
| **Mean (`mAP@[.5:.95]`)** | **0,2685** | **0,2860** | **`+1,75 pp`** | **0,2882** |

![Per-class AP trên Test T](v3_eval/per_class_ap_T.png)

---

## 4. Diễn biến huấn luyện 20 Epoch trên Val `V` (2.018 ảnh)

- Trên đánh giá định kỳ cuối mỗi epoch của `rfdetr` (`val/ema_mAP_50_95`, `eval_max_dets=500`), **`CB-Strat-QBC-Div`** đạt đỉnh **`0,3220`** tại **epoch 17 (Epoch 18/20)** — cao hơn đỉnh 20 epoch của `RND-s0` (`0,2966` ở cùng epoch 17) tới **`+2,54 pp`**.
- *(Ghi chú phương pháp đo: `trainer Val EMA = 0,3220` dùng `eval_max_dets=500` và backend `vernier` trong lúc train, còn `eval_V = 0,2882` / `Test T = 0,2860` dùng chuẩn `pycocotools` với `maxDets=100` và ngưỡng `t_low=0,05` thống nhất cho mọi run trong repo).*

| Epoch (1-based) | `train/loss` | Val EMA `mAP@50:95` | Val EMA `AP50` | Val EMA `AP75` | Val EMA `mAR@500` | Val `F1` | Ghi chú |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (ep 0) | 7,683 | 0,2764 | 0,4948 | 0,2625 | 0,4192 | 0,5112 | Hơn `RND-s0` (`0,260`) `+1,64 pp` |
| 2 (ep 1) | 7,385 | 0,2868 | 0,5091 | 0,2820 | 0,4274 | 0,5312 | Cuối chặng 1 |
| 4 (ep 3) | 7,266 | 0,3036 | 0,5388 | 0,2973 | 0,4931 | 0,5325 | Vượt mốc `0,30` ngay epoch 4 |
| 6 (ep 5) | 7,201 | 0,3059 | 0,5395 | 0,3029 | 0,5023 | 0,5346 | Best của chặng 2 (`3→7`) |
| 10 (ep 9) | 7,107 | 0,3104 | 0,5457 | 0,3033 | 0,5102 | 0,5449 | Best của chặng 3 (`8→12`) |
| 15 (ep 14) | 7,051 | 0,3201 | 0,5672 | 0,3131 | 0,5034 | 0,5510 | Trước `lr_drop=15` |
| 16 (ep 15) | 6,914 | 0,3172 | 0,5580 | 0,3046 | 0,5043 | 0,5486 | Sau `lr_drop=15` (loss giảm mạnh) |
| **18 (ep 17)** | **6,854** | **0,3220** | **0,5652** | **0,3101** | **0,5081** | **0,5541** | **Best EMA toàn run** (`+2,54 pp` vs `RND-s0`) |
| 20 (ep 19) | 6,838 | 0,3132 | 0,5542 | 0,3018 | 0,5083 | 0,5596 | Hoàn tất 12.500 steps |

![Đường cong huấn luyện 20 epoch](v3_eval/training_curve_20ep.png)
