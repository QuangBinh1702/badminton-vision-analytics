# Huấn luyện YOLO11n nhận diện người chơi cầu lông

Máy Windows chuẩn bị dữ liệu và chạy ứng dụng. Google Colab huấn luyện trên GPU. Bạn đăng nhập trực tiếp trên Google, không chia sẻ mật khẩu, mã xác thực hay token. Các ảnh có người thật. Chỉ tải lên khi được phép sử dụng, giữ thư mục Drive riêng tư và kiểm tra mã notebook trước khi cấp quyền Drive.

## 1. Chạy thử ngay với 6 ảnh

1. Trên [Google Drive](https://drive.google.com/), tạo thư mục **Badminton** trong **My Drive**. Tải [demo.zip](../badminton_data/training/demo.zip) lên đó, giữ nguyên tên và định dạng ZIP. Tệp nằm trên máy đã chuẩn bị dữ liệu, không lưu vào Git.
2. Mở [Colab](https://colab.research.google.com/), chọn **File → Upload notebook** rồi mở [train_colab.ipynb](train_colab.ipynb) trong thư mục `training` của dự án. Có thể lưu bản sao vào Drive.
3. Chọn **Runtime → Change runtime type → GPU**, ví dụ T4 nếu có, lưu và kết nối. [Colab có giới hạn tài nguyên](https://research.google.com/colaboratory/faq.html), đôi khi phải thử lại lúc khác. Không cần mua gói trả phí để thử nếu được cấp GPU miễn phí.
4. Chạy lần lượt từng ô bằng Shift+Enter. Chấp nhận kết nối Drive khi Colab hỏi. Nếu pip yêu cầu khởi động lại phiên, thực hiện rồi chạy lại từ ô kết nối Drive. Kiểm tra dòng in tên GPU.
5. Giữ `DEMO=True`, `RESUME=False`, `FINAL_TEST=False`. Ô giải nén phải báo train 4, val 1, test 1. Kiểm tra SHA256 bằng `Get-FileHash .\badminton_data\training\demo.zip` nếu cần.
6. Chạy ô huấn luyện và đánh giá. Sau một epoch, tìm `Badminton/runs/demo_v1_<mã dữ liệu>/` trên Drive. Kiểm tra có `weights/best.pt`, `val.json` và file .pt có tên phiên. Chờ Drive đồng bộ trước khi ngắt kết nối.

Demo chỉ thử luồng xử lý. Sáu ảnh có nhãn sơ bộ và rất ít ví dụ ở sân xa. Không dùng bản demo để thay model hiện tại hoặc kết luận về chất lượng. Không trộn demo vào bộ chính.

## 2. Duyệt dữ liệu trên Windows

Mở PowerShell tại thư mục dự án. Máy hiện tại đã có Python, Tkinter, Pillow và các thư viện cần thiết.

```powershell
Set-Location D:\Code\badminton-vision-analytics
$py = 'D:\venvs\badminton\Scripts\python.exe'
& $py -m training.dataset status
& $py -m training.review --split train --hard-first
```

Đã tạo nhãn nháp từ các khung phân bố đều trên từng video. Có thể dừng và chạy lại lệnh duyệt bất kỳ lúc nào.

| Tập | Video | Ảnh nháp | Mục đích |
|---|---|---:|---|
| train | Huy nhỏ + Trung vs cặp Tuấn Anh | 180 | Học người ở góc máy chéo |
| train | VID20261203201259 | 180 | Học các trường hợp che khuất |
| val | VID20261205195615 | 70 | Chọn checkpoint và thông số |
| test | cặp Hữu Chính vs double Huy | 70 | Kiểm tra cuối sau khi chọn model |

Các cờ `missing`, `weak`, `overlap` gợi ý thiếu người theo nửa sân, điểm thấp, hoặc khung chồng lấn. Chúng dùng vị trí chân ước lượng, có thể báo sai khi nhảy hoặc người chơi đổi sân. Duyệt cả ảnh dễ để giữ đa dạng. Thứ tự mặc định theo video và thời gian, bỏ `--hard-first` khi muốn xem theo thứ tự này.

| Thao tác | Tác dụng |
|---|---|
| Kéo chuột trái | Vẽ hộp xanh mới |
| Nhấp trong hộp vàng | Chấp nhận gợi ý điểm thấp, chuyển sang xanh |
| Chuột phải trong hộp xanh | Xóa hộp nhỏ nhất tại đó. Vẽ lại nếu cần sửa |
| Z / R | Hoàn tác / quay về nhãn máy |
| Enter | Lưu các hộp xanh rồi sang ảnh sau |
| S | Loại ảnh khỏi gói dữ liệu |
| ← / → | Di chuyển mà không phê duyệt |

**Quy tắc nhãn** dùng đúng một lớp `person` có ID 0 như ứng dụng. Khoanh mọi người thật nhận diện được trong ảnh, kể cả người sân bên, trọng tài và người đứng ngoài. Tracker lọc theo sân sau khi YOLO phát hiện. Khoanh sát phần cơ thể nhìn thấy từ đầu đến giày, bỏ vợt và bóng đổ. Tách từng người khi chồng lấn. Không tự đoán phần bị che kín, không gán người trên áp phích. Bỏ ảnh nếu quá khó phân biệt. Chỉ xác nhận ảnh trống khi thực sự không có người. Với ảnh nhỏ, phóng to cửa sổ duyệt.

```powershell
& $py -m training.review --split val
& $py -m training.review --split test
& $py -m training.dataset status
& $py -m training.dataset pack
```

Dùng thêm `--all` với lệnh review để mở lại cả ảnh đã lưu hoặc loại. `pending` là chưa duyệt, `approved` đã lưu, `skip` đã loại. `hard` có thể trùng với các nhóm trên. Tệp .review lưu riêng, không làm mất nhãn máy. Nên sao lưu thư mục `badminton_data/training` vì Git bỏ qua dữ liệu này.

Lệnh pack ghi lại `badminton_data/training/badminton.zip` từ các ảnh đã lưu. Chỉ cần một ảnh có người ở mỗi tập để đóng gói thử. Để đánh giá có ý nghĩa, hãy duyệt cả bộ trước khi chạy chính thức. Gói chứa data.yaml và các cặp images/labels theo [định dạng YOLO](https://docs.ultralytics.com/datasets/detect/). Công cụ từ chối ảnh trùng nội dung, ảnh thay đổi sau khi duyệt và nguồn trùng giữa các tập. Video cắt lại hay mã hóa lại cần tự kiểm tra để tránh trùng trận.

## 3. Huấn luyện chính thức trên Colab

1. Tải `badminton.zip` lên **My Drive/Badminton**. Nếu thay gói, đảm bảo đúng tên và SHA256 khớp với dòng lệnh pack.
2. Chạy lại notebook từ đầu. Đặt `DEMO=False`, `VERSION='v1'`, `RESUME=False`. Mặc định 50 epoch, ảnh 960, batch 4 và dừng sớm sau 10 epoch không cải thiện. Đây là cấu hình khởi đầu. Kiểm tra số ảnh train, val, test khớp với số đã duyệt.
3. Khi mất phiên, kết nối lại GPU, chạy lại các ô cài đặt, Drive, cấu hình và giải nén với cùng ZIP, VERSION, DEMO và `RESUME=True`. Chạy ô huấn luyện để tiếp tục từ `weights/last.pt` sau epoch đã lưu. Nếu lần trước hoàn tất, bỏ qua ô huấn luyện và chạy đánh giá. Nếu chưa có checkpoint, đổi VERSION và chạy mới với RESUME=False.
4. Nếu hết bộ nhớ GPU, thử BATCH=2 rồi 1, sau đó giảm SIZE xuống 768 hoặc 640. Dùng VERSION mới khi đổi cấu hình. Nếu Drive báo hết dung lượng, giải phóng chỗ trước khi chạy. Nếu thiếu file, kiểm tra chữ hoa, đuôi .zip và thư mục trong My Drive.
5. Chạy ô đánh giá để so sánh `base` và `tuned` trong `val.json`. Recall cao hơn thường tương ứng ít bỏ sót, precision cao hơn tương ứng ít bắt nhầm. Xem thêm mAP50-95 để đánh giá độ khớp bbox. Nếu kết quả kém, rà nhãn, bổ sung góc máy khác và giữ nguyên tập val, test. Các điểm này đo phát hiện người trên toàn ảnh, không đo ID, vị trí chân hay độ chính xác nhận sân.
6. Khi đã chọn cấu hình theo val, đặt `FINAL_TEST=True` và chạy ô cuối để ghi `test.json`. Tải file `person_v1_<mã dữ liệu>.pt` ở thư mục phiên về máy. Đây là bản sao của best.pt. Đối chiếu SHA256 với notebook trước khi sử dụng. [Hướng dẫn train của Ultralytics](https://docs.ultralytics.com/modes/train/) giải thích các tham số.

## 4. Thử model trên trận để riêng

Lưu file tải về thành `weights\badminton_v1.pt`. Chỉ dùng checkpoint từ nguồn tin cậy. Không ghi đè `weights\yolo11n.pt`. Tại cùng cửa sổ PowerShell, dùng video VID20261203194049 chưa đưa vào bộ nhãn.

```powershell
Get-FileHash .\weights\badminton_v1.pt
$video = 'D:\VID20261203194049.mp4'
& $py -m badminton_analytics.cli analyze $video --players 4 --duration 15 --no-highlights --no-challenges --out badminton_data/base.mp4
& $py -m badminton_analytics.cli analyze $video --players 4 --duration 15 --no-highlights --no-challenges --yolo weights/badminton_v1.pt --out badminton_data/tuned.mp4
```

Kiểm tra ảnh chồng vạch sân, người sân xa, đổi ID và khung nhầm vào khán giả ở cùng thời điểm. Chọn thêm đoạn đông người qua `--start`. Cả `live` và `serve` nhận cùng tùy chọn `--yolo`. Bỏ tùy chọn này để quay lại model gốc. Có thể sao chép cùng file .pt lên các máy khác.

## 5. Bổ sung dữ liệu

Ví dụ với video mới, mỗi video chỉ chọn một tập. Dùng `--players 2` cho đánh đơn. Nếu tự dò sân thất bại, thêm `--court duong_dan.json` với bốn góc đã kiểm tra. Chạy lại cùng lệnh sẽ bỏ qua ảnh đã có. Để đổi số ảnh trên cùng nguồn, dùng thư mục dữ liệu khác và giữ cùng cách chia tập.

```powershell
& $py -m training.dataset collect 'D:\tran_moi.mp4' --split train --count 100 --players 4
& $py -m training.review --split train
& $py -m training.dataset pack
```

Tham số `--root` đứng trước collect, status hoặc pack và phải trùng với `--root` của training.review khi dùng thư mục khác. Trên máy mới cần cài dự án và Tkinter, tải weights bằng `python -m badminton_analytics.cli weights --dir weights`. Các công cụ training chạy từ thư mục gốc của mã nguồn.

## 6. Chuẩn bị dữ liệu và fine-tune YOLO11n-Pose

Tận dụng lại 500 ảnh đã duyệt khung người ở mục 2 (tạo nháp 17 khớp tự động trên từng khung đã duyệt, không ghi đè dữ liệu bbox cũ):

```powershell
Set-Location D:\Code\badminton-vision-analytics
$py = 'D:\venvs\badminton\Scripts\python.exe'

# 1. Tự tạo nháp 17 khớp xương từ các ảnh đã duyệt bbox
& $py -m training.pose_dataset bootstrap
& $py -m training.pose_dataset status

# 2. Mở giao diện phóng to từng người để sửa khớp sai / đánh dấu khớp bị che
& $py -m training.pose_review --split train --hard-first
& $py -m training.pose_review --split val --hard-first
& $py -m training.pose_review --split test --hard-first

# 3. Đóng gói dữ liệu Pose cho Google Colab
& $py -m training.pose_dataset pack
```

1. Tải `badminton_data/training/badminton_pose.zip` lên **My Drive/Badminton**.
2. Mở Google Colab, tải lên [train_pose_colab.ipynb](train_pose_colab.ipynb), bật **GPU** và chạy tuần tự các ô.
3. Tải model xuất ra (`pose_v1_<mã dữ liệu>.pt`) lưu vào `weights/pose_v1.pt` rồi kiểm thử:

```powershell
& $py -m badminton_analytics.cli analyze "D:\VID20261203194049.mp4" --players 4 --duration 20 --no-highlights --no-challenges --yolo weights/pose_v1.pt --out badminton_data/pose_v1_test.mp4
```

## 7. Hướng thương mại Apache-2.0: YOLOX-s + RTMPose-s (ONNX)

Khi đặt `weights/yolox_s.onnx` (và tùy chọn `weights/rtmpose_s.onnx`) trong thư mục `weights/`, ứng dụng mặc định dùng ONNXRuntime (Apache-2.0) mà không cần nạp thư viện AGPL `ultralytics`:

```powershell
# Chạy bằng bộ mặc định YOLOX-s + RTMPose-s
& $py -m badminton_analytics.cli analyze "D:\VID20261203194049.mp4" --players 4 --duration 20 --out badminton_data/yolox_rtmpose.mp4

# Tắt RTMPose (chỉ dùng bbox YOLOX-s) hoặc chỉ định model fine-tune riêng:
& $py -m badminton_analytics.cli analyze "D:\VID20261203194049.mp4" --players 4 --pose none
& $py -m badminton_analytics.cli analyze "D:\VID20261203194049.mp4" --players 4 --yolo weights/yolox_s_v1.onnx --pose weights/rtmpose_s_v1.onnx
```

### Đóng gói COCO & Train lại YOLOX-s / RTMPose-s trên Colab

Tận dụng lại chính bộ 500 ảnh đã duyệt (và bộ pose đã duyệt) mà không cần sửa lại định dạng:

```powershell
Set-Location D:\Code\badminton-vision-analytics
$py = 'D:\venvs\badminton\Scripts\python.exe'

# 1. Xuất bộ bbox COCO cho YOLOX-s -> badminton_data/training/badminton_coco.zip
& $py -m training.dataset pack-coco

# 2. (Khi đã duyệt thêm pose ở val/test) Xuất bộ pose COCO cho RTMPose-s -> badminton_data/training/badminton_pose_coco.zip
& $py -m training.pose_dataset pack-coco
```

1. Upload `badminton_coco.zip` (hoặc `badminton_pose_coco.zip`) lên **My Drive/Badminton**.
2. Dùng [train_yolox_colab.ipynb](train_yolox_colab.ipynb) để fine-tune YOLOX-s và [train_rtmpose_colab.ipynb](train_rtmpose_colab.ipynb) để fine-tune RTMPose-s.
3. Tải file `.onnx` về thư mục `weights/` và truyền qua `--yolo` / `--pose`.



### Fine-tune ReID tự giám sát (không gán nhãn danh tính)

Mạng ReID gốc (`yolo26n-reid.onnx`) không tách được người nữ ở xa khỏi người nam áo xám. Thay vì gán nhãn, tool cắt
*tracklet* từ chính video của bạn: box nối tiếp không mơ hồ = cùng người; hai tracklet cùng lúc ở hai chỗ khác nhau =
hai người khác nhau (chi tiết: `badminton_analytics/reid_harvest.py`).

```powershell
# 1. Cắt crop từ mỗi video (CPU, ~15 phút / video 7 phút; --exclude để chừa các đoạn đã gán nhãn dùng đánh giá)
& $py tools/harvest_reid.py "D:\VID20261205195615.mp4" --court eval/courts/vid195615.json --name vid195615 --out badminton_data/reid --stride 12 --exclude 90-120
#    Đổi --exclude / --stride / sân / model thì tool tự dò lại. Crop chỉ lấy nửa giữa của box, đúng như lúc theo dõi
#    (Appearance.CROP_W): crop cắt trước 28/12/2026 lấy cả box, nên cắt lại trước khi train lần sau.
# 2. Crop gán tay để theo dõi chất lượng (không dùng để train) + số liệu của mạng gốc
& $py tools/eval_reid.py --clip eval/identity/vid195615_90-120s.json eval/courts/vid195615.json
# 3. Đóng gói cho Colab, upload badminton_data/reid_kit.zip lên My Drive/Badminton
& $py tools/pack_reid_kit.py
```

4. Mở [train_reid_colab.ipynb](train_reid_colab.ipynb), chạy hết các ô (1500 bước, vài phút trên T4; CPU cũng chạy được, ~1 giây/bước). Kết quả `reid_ft.onnx` có
   **cùng đồ thị ONNX** với mạng gốc, chỉ khác trọng số.
5. Đánh giá: `python tools/eval_reid.py --clip ... --onnx weights/yolo26n-reid.onnx reid_ft.onnx`, rồi chạy tracker với
   `python tools/track_clip.py ... --reid reid_ft.onnx --labels ...` và so sánh với số liệu trong `eval/identity/README.md`.
