# Hướng dẫn cài đặt & chạy nhanh (Windows / Local)

**Huấn luyện YOLO riêng** — [Duyệt ảnh, chạy Google Colab, đánh giá và nạp model](training/README.md) · [Notebook Colab](training/train_colab.ipynb)

Tài liệu này tổng hợp quy trình thực tế để cài đặt, tải weights, chạy phân tích video và chạy bộ test cho **Badminton Analytics v0.9.1** trên máy Windows hiện tại.

---

## 1. Môi trường đã dựng sẵn trên máy này

* **Mã nguồn:** `D:\Code\badminton-vision-analytics`
* **Virtualenv:** `D:\venvs\badminton` (Python 3.11, dùng `--system-site-packages` để kế thừa `torch`, `scipy`, `opencv-python-headless`, `fastapi`, `pytest`...)
* **Weights đã tải & kiểm tra SHA-256 tại `.\weights\`:**
  * `yolo11n.pt` (phát hiện người)
  * `TrackNet_best.pt` (theo dõi quả cầu)
  * `yolo26n-reid.onnx` (nhận diện ngoại hình VĐV)
* **Đã xác minh:** Load & warmup cả 3 model trên CPU thành công; `93 passed, 10 skipped` với `pytest -v`.

---

## 2. Mở terminal & kích hoạt môi trường

Mỗi lần mở PowerShell mới tại `D:\Code\badminton-vision-analytics`:

```powershell
D:\venvs\badminton\Scripts\Activate.ps1
```

*(Nếu PowerShell báo lỗi chặn chạy script, chạy trước lệnh sau trong cùng cửa sổ rồi kích hoạt lại:)*

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

---

## 3. Chạy phân tích với video của bạn

### A. Chế độ Offline (`analyze`) — khuyến nghị trên máy không có GPU

* **Đánh đơn** (`--names "Người gần camera;Người xa camera"`):
  ```powershell
  badminton-analytics analyze "D:\duong_dan\video.mp4" --players 2 --names "An;Bình"
  ```
* **Đánh đôi** (`--names "Gần-trái,Gần-phải;Xa-trái,Xa-phải"` theo góc nhìn đầu video):
  ```powershell
  badminton-analytics analyze "D:\duong_dan\video.mp4" --players 4 --names "Việt,Đạt;Khang,Lâm"
  ```

**Các tham số hữu ích khi chạy trên CPU:**
* `--duration 15` : chỉ xử lý 15 giây đầu để test nhanh (~1–2 phút trên CPU).
* `--start 30` : bắt đầu cắt từ giây thứ 30.
* `--reuse` : dùng lại kết quả nhận diện người/cầu đã lưu ở `*_cache.pkl` (chỉ chạy lại phần tính sự kiện & vẽ video, rất nhanh).
* `--no-render` : chỉ xuất file JSON thống kê, bỏ qua bước vẽ video.
* `--no-challenges` / `--no-highlights` : bỏ qua xuất ảnh/clip Challenge hoặc Replay highlight.
* `--court court.json` : dùng tọa độ 4 góc sân đã chọn sẵn (nếu tự dò bị lệch).
* `--no-local-search` tắt cả hai bước tìm lại người ở `analyze` và `live`. Mặc định, khi thiếu người, tracker thử dùng các khung YOLO có điểm từ 0,10 đến dưới 0,25 ở lượt dò chính. Chúng chỉ dùng để nối tiếp người đã thấy, không dùng để khởi tạo hay học ngoại hình. Nếu chưa có mẫu ngoại hình ổn định, tracker chỉ nối tối đa 0,2 giây khi khung gần như trùng với lần thấy trước.
* Nếu vẫn thiếu người đã có mẫu ngoại hình và chiều cao tham chiếu, tracker dò lại quanh vị trí Kalman dự đoán trong tối đa 0,5 giây kể từ lần thấy gần nhất ở lượt dò chính. Tổng số lượt dò bổ sung được giới hạn ở 10 lần/giây video.

Trong `*_stats.json` hoặc JSON tổng kết live, `local_search.weak_recovered` đếm số lần dùng được khung điểm thấp từ lượt chính. `local_search.attempts` đếm lượt chạy YOLO bổ sung và `local_search.recovered` đếm kết quả được chấp nhận từ các lượt đó. Một người có thể được tìm lại nhiều lần. Khi bật/tắt tính năng hoặc dùng cache từ bản cũ, `--reuse` sẽ phân tích lại một lần.

**Kết quả sinh ra (cùng thư mục với video hoặc theo `--out`):**
* `*_court_check.jpg` — ảnh kiểm tra vạch sân (nên mở xem đầu tiên).
* `*_analysed.mp4` — video đã vẽ HUD, hiệu ứng smash, replay hay nhất và thẻ tổng kết MVP.
* `*_stats.json` — toàn bộ dữ liệu: `% tracked_pct`, quãng đường (`distance_m`), danh sách cú đánh (`hits`), tốc độ, kết luận `challenges`.
* `*_challenges/` & `*_highlights/` — ảnh và clip slow-motion cho từng pha IN/OUT và các pha cầu hay.

---

### B. Chế độ Live Engine (`live`) — xuất bản tin từng frame (JSONL)

```powershell
badminton-analytics live "D:\duong_dan\video.mp4" --players 2 --names "An;Bình" --max-frames 300 --jsonl out.jsonl --summary sum.json
```

> **Lưu ý:** Trên CPU (không có GPU NVIDIA), `live` vẫn chạy ra kết quả giống hệt nhưng tốc độ chỉ đạt ~6–7 fps (không đạt 30 fps thời gian thực). Cần GPU NVIDIA để chạy luồng RTSP/RTMP thời gian thực.

---

### C. Giao diện Web Demo (`serve`)

```powershell
badminton-analytics serve --samples .\samples
```

Mở trình duyệt vào `http://127.0.0.1:8000` để:
* Chọn video từ `.\samples\` hoặc **tải video trực tiếp** từ máy lên.
* Xem độ khớp vạch sân và **kéo tay 4 góc sân** trực quan nếu tự dò bị lệch.
* Xem bảng số liệu, bản đồ sân, danh sách cú đánh và thư viện Challenge (`.\badminton_data\`).

---

### D. Sửa góc sân thủ công bằng GUI (khi vạch sân tự dò bị lệch)

Nếu dùng `tools/pick_court.py`, cần bản OpenCV có GUI (trên môi trường hiện tại đang dùng `opencv-python-headless`):

```powershell
pip install --no-cache-dir --no-deps "opencv-python==4.10.0.84"
python tools/pick_court.py "D:\duong_dan\video.mp4" court.json
```

Click theo thứ tự **4 góc ngoài cùng (vạch đôi)**: `xa-trái` → `xa-phải` → `gần-phải` → `gần-trái`, nhấn `s` để lưu `court.json`, rồi truyền `--court court.json` vào lệnh `analyze` / `live`.

---

## 4. Chạy bộ test tự động (`pytest`)

```powershell
pytest -v
```

* **Không cần video mẫu / không cần GPU:** `93 test` logic, tracker, Challenge, Highlight, streaming H.264/preview chạy và pass hoàn toàn.
* **Khi có 4 video mẫu gốc trong `.\samples\`:** đặt các file sau vào `D:\Code\badminton-vision-analytics\samples\`:
  * `test_japan_open_2024.mp4`
  * `test_jo2022_singles.mp4`
  * `test_6rallies_odense.mp4`
  * `test_doubles_2rallies_1080p.mp4`
  Khi chạy `pytest -v` (hoặc chạy riêng `pytest tests/test_end_to_end.py -v`), hệ thống sẽ tự kích hoạt thêm **9 test end-to-end** trên video thật (chạy trên CPU sẽ mất vài phút).
* **Test riêng CUDA:** `test_gpu_shrink_is_pixel_identical_to_cv2` tự động `SKIPPED` nếu máy không có GPU NVIDIA.

---

## 5. Quy trình dựng lại môi trường từ đầu (nếu chuyển máy / cài mới)

1. Tạo venv kế thừa các gói hệ thống trên ổ `D:` (tránh tốn dung lượng ổ `C:`):
   ```powershell
   $env:TEMP = "D:\tmp"; $env:TMP = "D:\tmp"; New-Item -ItemType Directory -Force D:\tmp | Out-Null
   py -3.11 -m venv --system-site-packages D:\venvs\badminton
   D:\venvs\badminton\Scripts\Activate.ps1
   ```
2. Cài `ultralytics` và gói dự án, đồng thời gỡ `numpy 2.x` / `opencv-python 5.x` nếu bị kéo lên làm xung đột với `scipy 1.11.4`:
   ```powershell
   pip install --no-cache-dir ultralytics
   pip uninstall -y numpy opencv-python
   pip install --no-cache-dir --no-deps -e .
   ```
3. Kiểm tra nhanh tương thích thư viện:
   ```powershell
   python -c "import numpy, scipy.optimize, cv2, torch, ultralytics; print('OK:', numpy.__version__, scipy.__version__, cv2.__version__, ultralytics.__version__)"
   ```
4. Tải weights (truyền `SSL_CERT_FILE` từ `certifi` để tránh lỗi SSL của `urllib` trên Windows):
   ```powershell
   $env:SSL_CERT_FILE = (python -c "import certifi; print(certifi.where())")
   badminton-analytics weights --dir .\weights
   ```
