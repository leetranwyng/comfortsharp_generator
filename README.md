# COMFORT# Synthetic Data Generator for SymPL & SpatialASM

Bộ công cụ sinh dữ liệu tổng hợp **COMFORT#-style** bằng **Blender 4.0 (Cycles CUDA/CPU)** dựa trên mã nguồn `CSE405` của tác giả paper **SymPL (CVPR 2026)**, mở rộng đầy đủ cho cả **4 task allocentric** và xuất trực tiếp dữ liệu huấn luyện **SpatialASM (SFT Thiết kế A, SFT Thiết kế B — SymPL Layout, và GRPO View-Imagination RL)**.

## Cấu trúc thư mục
- `CSE405/`: Repo gốc của tác giả SymPL (giữ nguyên để đối chiếu nguồn gốc; đã khôi phục `base_scene_centered.blend1` → `assets/base_scene_centered.blend`).
- `assets/asset_registry.json`: Bảng cấu hình 12 asset chuẩn COMFORT# (`Sofa`, `Chair`, `Dog`, `Duck`, `Penguin`, `Laptop`, `Sophia`, `Cat`, `Refrigerator`, `Horse`, `Camel`, `Snowman`) theo đúng thứ tự `CSE405/data_generation/constants.py`.
- `assets/raw/`: Đặt 12 file CC0 thô (`.glb` / `.fbx` / `.obj` / `.blend`) vào đây.
- `comfortsharp_gen/`:
  - `constants.py`: Hằng số, prompt chuẩn COMFORT# (Hình S2/S15–S18 Phụ lục SymPL) và prompt SpatialASM.
  - `geometry.py`: Toán hình học 3D/2D, phép chiếu OpenCV/Blender (SpatialASM Eq. 11–12), lưới `100×100`, kiểm chứng nhãn 2 chiều, lấy mẫu 4 camera RL và xây dựng tọa độ SymPL.
  - `sampler.py`: Sinh scene manifest cho 4 task (`left_right`, `closer`, `visibility`, `facing`), cặp **Counterfactual xoay viewer 180°**, và **COMFORT-Multi** (20 góc camera cầu), chia split nghiêm ngặt theo `scene_id`.
  - `normalize_assets.py`: Chuẩn hóa 12 mesh thô về cùng quy ước (`+X` là mặt trước, đáy `z=0`, scale chuẩn) + render ảnh lưới kiểm định `calibration_sheet.png`.
  - `blender_renderer.py`: Renderer Blender 4.0 Cycles CUDA/CPU sạch (khắc phục toàn bộ lỗi của `CSE405/data_generation/utils.py`), xuất đồng thời `rgb.jpg`, `allo_view.jpg` (Thiết kế A), `bev_view.jpg` (Thiết kế B), và `rl_view_{0..3}.jpg` (RL GRPO).
  - `sympl_layout.py`: Vẽ ảnh layout SymPL Setting 5 và kiểm tra độ trung thực `layout -> answer`.
  - `spatialasm_builder.py`: Tạo bộ JSONL/TSV hoàn chỉnh (`sft_design_a_*.jsonl`, `sft_design_b_*.jsonl`, `rl_spatialasm_*.jsonl`, `qa_*.jsonl`, `comfortsharp_*.tsv`).
  - `run_shards.py`: Điều phối đa GPU (hỗ trợ **Kaggle 2× T4**), đóng gói ảnh theo shard `.tar` + `--resume`.
- `notebooks/kaggle_comfortsharp_generator.ipynb`: Notebook Kaggle ngắn gọn gọi trực tiếp code trong repo này.

## Quy trình chạy nhanh trên Kaggle (2× T4)
1. Đẩy repo này lên GitHub (nhớ kèm `assets/base_scene_centered.blend`, có thể exclude `CSE405/` nếu muốn nhẹ).
2. Tải 12 file `.glb` CC0 đặt đúng tên (`Sofa.glb`, ..., `Snowman.glb`) và tạo 1 Kaggle Dataset private `comfortsharp-raw-assets` (hoặc đặt `USE_DUMMY_ASSETS = True` để dry-run ngay trước khi tải mesh).
3. Mở `notebooks/kaggle_comfortsharp_generator.ipynb` trên Kaggle, chọn **Accelerator: GPU T4 x2**, điền `REPO_URL` và chạy:
   - **Lần 1 (`PRESET = "pilot"`)**: Chạy ~2 phút để xem `calibration_sheet.png` (chỉnh `yaw_fix_deg` nếu vật nào quay lệch mũi tên đỏ `+X`) và kiểm tra 5 góc nhìn mẫu.
   - **Lần 2 (`PRESET = "full"`)**: Bấm **Save & Run All** (~3–4.5 giờ chạy nền trên 2× T4) → xuất toàn bộ shard `.tar` + `annotations/` vào `/kaggle/working/comfortsharp_dataset` → bấm **New Dataset** để lưu vĩnh viễn trên Kaggle!

## Kiểm thử offline trên máy local (không cần Blender)
```bash
python -m unittest discover -s tests -v
```
