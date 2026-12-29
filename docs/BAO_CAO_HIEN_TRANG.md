# Báo cáo hiện trạng AI – Badminton Analytics v0.9.1

Ngày đo ban đầu: 13/12/2026 · Commit: `98ed70f` · Cập nhật 17/12/2026 sau 3 đợt khắc phục (mục 5.1–5.4) · **Cập nhật 19/12/2026**: đổi bộ dò người sang YOLOX-s + RTMPose, theo dõi định danh 4 người (mục 5.5, 6.3). Mục 6 ghi rõ cái gì đã sửa, cái gì chưa. Chi tiết từng đợt: `docs/KE_HOACH_TOI_UU.md`. **Các thay đổi 18–19/12 chưa commit.**

> **Tóm tắt (cập nhật 24/12):** lỗi người sân xa bị mất tên, bị tráo tên, hoặc tên nhảy sang người đứng ngoài sân đã **giảm rõ**. Trên 3 đoạn video đánh đôi có đáp án (mỗi đoạn chạy 6 lần rồi lấy trung bình), video kết quả gán đúng người **98,5 %** thời điểm kiểm tra; bản 19/12 đo cùng cách là 94,5 %. Bản mới cũng tốt hơn hoặc ngang bản cũ trên 5 đoạn khác chưa từng dùng để chỉnh (so bằng mắt). Tất cả vẫn là video của người phát triển, nên **nhóm cần thử ở sân khác** (mục 5.5, 7).

## 1. Bản AI hiện tại

Phân tích trận cầu lông từ **một camera cố định**, chạy **live** (mỗi khung hình một bản tin JSON, trễ cố định ~1,3 s) hoặc **offline** (video có overlay + `*_stats.json`). Đến 17/12 chỉ dùng model có sẵn + luật hình học/vật lý. **Từ 18–19/12 có fine-tune hai model (bộ dò người và ReID)**, xem bảng và mục 5.5; TrackNetV3 và dò sân vẫn chưa train.

| Thành phần | Model / thuật toán |
|---|---|
| Phát hiện người | Mặc định trong code: `yolox_s.onnx` (Apache-2.0, ONNXRuntime), nếu thiếu thì YOLO11n-pose / YOLO11n (AGPL). Bản đã fine-tune trên ~500 ảnh nhãn tay của nhóm: `weights/yolox_s_badminton_v1.onnx` (truyền bằng `--yolo`). 5 lần/giây (đơn), 10 lần/giây (đôi). Ảnh đầy đủ 640 px nên người sân xa rất nhỏ; khi thiếu người ở nửa xa, tracker cắt nửa sân đó và dò lại |
| Khung xương | RTMPose-s (ONNX), tùy chọn (`--pose none` để tắt) |
| Nhận lại người (giữ nhãn) | yolo26n-reid (ONNX) + histogram màu áo + Hungarian. **Bản fine-tune tự giám sát `weights/reid_ft.onnx`** (cùng đồ thị ONNX, chỉ khác trọng số; chọn bằng `--reid`). File này **gửi riêng cho nhóm**, không nằm trong repo; mặc định vẫn là mạng gốc |
| Theo dõi cầu | TrackNetV3 (checkpoint chính thức, 8 frame + ảnh nền median, 512×288) |
| Hiệu chỉnh sân | Vạch trắng → Hough → khớp mô hình sân BWF → homography (tự động, sửa tay được) |
| Cú đánh, tốc độ, loại cú | Luật quỹ đạo + luân phiên hai bên; tốc độ = mô hình lực cản bậc hai |
| Challenge IN/OUT | Điểm rơi + đo trực tiếp tới vạch sơn trên ảnh |

## 2. Môi trường chạy (máy local, không phải server/edge)

| | |
|---|---|
| GPU | NVIDIA GeForce **GTX 1070 Ti** 8 GB (Pascal), driver 580.196, CUDA 13.0 |
| CPU | Intel Core i5-8400 (6 nhân / 6 luồng, 2,8 GHz) |
| RAM | 15 GB |
| OS | Ubuntu 24.04.5, kernel 7.0 |
| Phần mềm | Python 3.11.9, PyTorch 2.6.0+cu124, Ultralytics 8.4.219, OpenCV 5.1 |

Lưu ý: GPU dùng chung với màn hình desktop (Xorg/GNOME/Firefox chiếm sẵn ~660 MB VRAM). Số VRAM dưới đây là **phần tăng thêm** do AI.

## 3. Tốc độ chạy + mức tiêu thụ tài nguyên

### 3.1. Đo mới (13/12/2026) – thông lượng tối đa
Engine live (`badminton-analytics live <file>`) chạy hết tốc độ trên file, không vẽ video, đo bằng `/usr/bin/time -v` + `nvidia-smi` (lấy mẫu 200 ms, tính cả lúc nạp model và dò sân).

| Clip | Độ phân giải | Chế độ | Tốc độ xử lý | GPU load (TB / đỉnh) | VRAM AI | CPU | RAM (đỉnh) |
|---|---|---|---|---|---|---|---|
| test_japan_open_2024 (494 frame) | 1080p 30 fps | Đơn, GPU | **65 fps** (≈ 2,2× thời gian thực) | 27 % / 65 % | ~750 MB | 112 % (≈ 1,1 nhân) | 1,68 GB |
| test_doubles_2rallies (1022 frame) | 1080p 30 fps | Đôi (4 người), GPU | **41 fps** (≈ 1,35× thời gian thực) | 39 % / 68 % | ~810 MB | 113 % | 1,81 GB |
| test_jo2022_singles (1039 frame) | 720p 30 fps | Đơn, GPU | **78 fps** (≈ 2,6× thời gian thực) | 39 % / 70 % | ~760 MB | 108 % | 1,64 GB |
| test_japan_open_2024 (300 frame) | 1080p 30 fps | Đơn, **chỉ CPU** | **7 fps** – không đủ cho live | – | – | 405 % (≈ 4 nhân) | 1,62 GB |

Nạp model + dò sân lúc khởi động: ~8–10 s (chỉ một lần mỗi phiên).

### 3.2. Chạy live đúng 30 fps (số đo trong README, dịch vụ `serve`, 1 phiên)
| Cấu hình | CPU | GPU load | RAM |
|---|---|---|---|
| 1080p, có người xem preview | 66 % | 16 % | ~1,5 GB |
| 1080p, không ai xem preview | 61 % | – | ~1,5 GB |
| 720p, có preview | 96 % | 19 % | ~1,5 GB |
| 2 phiên 1080p song song | 119 % | 29 % | ~1,5 GB, 0 lần đứng hình > 100 ms |

Chi phí theo khung hình (1080p đơn, GPU): ~12,9 ms/khung hình; khung hình thường ~11 ms, cứ 8 khung hình có một nhịp ~60 ms (TrackNet chạy theo lô). Vẽ HUD: 4,5–12 ms/khung hình tuỳ độ phân giải/số người.

**Kết luận tài nguyên:** 1 GTX 1070 Ti giữ được 30 fps thời gian thực cho 1080p cả đơn lẫn đôi, còn dư; ước tính chịu được ~2 phiên 1080p đánh đơn. VRAM ~0,8 GB/phiên (do kích thước model, không tăng theo độ phân giải). Không có GPU thì không chạy live được.

## 4. Đã đạt được

**Tính năng đang chạy được** (cả live và offline, cùng một bộ thuật toán):
- Tự dò sân từ vạch kẻ (đa số clip khớp hoàn hảo); sửa tay 4 góc trên trang demo nếu lệch. Tự nhận lại sân khi cắt cảnh/đổi góc máy.
- Theo dõi 2 hoặc 4 người, nhãn tên + vòng elip dưới chân, quãng đường di chuyển (m), bản đồ sân.
- Theo dõi cầu, đếm cú đánh, người đánh, tốc độ cầu (km/h), loại cú đánh (serve/smash/clear/drop/drive/net/lift).
- Challenge IN/OUT: ảnh + video quay chậm làm minh chứng, có sai số và cờ "chưa chắc chắn".
- Replay highlight mỗi pha cầu, thẻ tổng kết MVP; **MVP và danh hiệu có trong API** (`awards`, từ 17/12).
- Dịch vụ HTTP/WebSocket + trang demo; nhận RTSP/RTMP/HLS/file; tự kết nối lại khi luồng đứt, xếp hàng khi hết chỗ (từ 17/12).
- Tự dò sân cả góc chéo/góc ngang ở sân phong trào (từ 17/12; trước chỉ góc truyền hình).
- Test tự động: 86 → 100 đạt (17/12) → 157 đạt, 10 bỏ qua (19/12) → 164 đạt, 10 bỏ qua (24/12) → **180 đạt, 10 bỏ qua** (29/12, thêm 16 test cho các lỗi tìm được khi review code).

**Độ chính xác / ổn định bước đầu:**
| Hạng mục | Kết quả |
|---|---|
| Theo dõi cầu (so nhãn từng frame, 1.039 frame) | Accuracy 97,2 % · Precision 98,2 % · Recall 98,7 % · F1 0,985 |
| Đếm cú đánh (soi tay, 2 clip đơn) | 19/19 và 28/28 cú hợp lý; thời điểm lệch ±4 frame |
| Live ≡ offline (clip đơn 16 s) | 19/19 cú cùng khung hình và người đánh; tốc độ lệch ≤ 0,12 km/h |
| Dò người 5 lần/giây so với mọi khung hình (3 clip đơn, 77 cú) | 73/77 cú trùng tuyệt đối, 76/77 trong ±2 frame; 7/7 kết luận in/out giống nhau |
| Challenge (1 pha rơi thật, 720p) | Đúng khung hình chạm sân; IN, cách vạch 17,3 cm, sai số ±1,4 cm – khớp ảnh phóng to 10× |
| Đánh đôi (1 clip 34 s) | 4 người được theo dõi > 85 % khung hình; live/offline 40 vs 39 cú, lệch ~7 cú |
| Đo lại lần này (13/12) | 19 cú (japan_open), 27 cú (jo2022), 41 cú (đôi) – khớp các lần chạy trước |

## 5. Đã khắc phục (13/12 → 17/12/2026) – số liệu trước/sau

Máy đo như mục 2. Clip phong trào: cửa sổ 40 s (giây 90–130), đánh đôi, sân A (Hữu Chính, Huy nhỏ, Huy + Quân) và Pengo. Clip truyền hình: cả clip. Lệnh đo: `python tools/bench.py` (số lưu trong `bench/`).

### 5.1. Dò sân, theo dõi người/cầu ở video phong trào (đợt 1)

| Clip | Sai số sân (cm) | % khung hình theo dõi được người | % khung hình thấy cầu | Số cú đánh | Cắt cảnh giả (offline) |
|---|---|---|---|---|---|
| Hữu Chính (góc chéo) | 961 → **28** | 51 → **95** | 18 → **74** | 2 → 42 | 0 → 0 |
| Huy nhỏ (góc ngang, máy rung) | 1 828 → **29** | 0 → **96** | 46 → 38 ¹ | 0 → 16 | 9 → **0** |
| Huy + Quân (góc chéo) | 293 → **28** | 50 → **94** | 29 → **47** | 12 → 20 | 0 → 0 |
| 4 clip truyền hình | giữ nguyên | giữ nguyên | giữ nguyên | 19 / 27 / 39 / 31 giữ nguyên | giữ nguyên |

¹ Trước không bám được người nên lấy cả cầu của sân bên cạnh; giờ chỉ giữ cầu của sân đang theo dõi.
Lưu ý: số cú đánh ở sân A là **số đếm, chưa phải độ chính xác** – xem 6.1.

### 5.2. Chạy thật: luồng trực tiếp, nhiều người dùng, video điện thoại (đợt 2)

| Hạng mục | Trước | Sau |
|---|---|---|
| Luồng bị ngắt giữa chừng | phiên kết thúc | tự nối lại: 4/4 lần (720p), 4/4 lần (1080p 60 fps đôi), mỗi lần ~2 s |
| Người dùng vượt số phiên cho phép | bị từ chối (HTTP 429) | xếp hàng (tối đa 8), tự chạy khi có chỗ |
| Tab đóng mà phiên vẫn chạy | giữ chỗ mãi | không ai theo dõi 90 s → tự dừng (API có `keep_alive`) |
| Sân sai vẫn báo "tin cậy" (IMG_5931) | sân vẽ lên tường, số liệu sai | báo "không tìm thấy sân", yêu cầu căn tay |
| Căn tay khi góc sân ngoài khung hình | không căn được | kéo chấm ra ngoài khung + nút "Khớp vào vạch": sai số trung vị 102 → **32 cm** (14/15 lần tốt hơn) |
| Video cắt mất nửa sân gần (2/4 góc ngoài khung) | — | theo dõi người 96,8 %, cầu 74 %; tự dò sân vẫn được (31 cm) |
| Đường live trên sân A (chưa từng đo) | — | sai số sân 25–32 cm, theo dõi người 95–96 % |
| Video tải lên | giữ mãi | tự xoá sau 24 h nếu không còn dùng |

### 5.3. Tốc độ cầu, loại cú, MVP, tên VĐV, hiệu ứng (đợt 3)

| Clip | Cú > 300 km/h (vô lý) | Nhanh nhất (km/h) | % cú có tốc độ | MVP trong API |
|---|---|---|---|---|
| Hữu Chính | 3 → **0** | 338 → 146 | 83 → 26 | không → có |
| Huy nhỏ | 1 → **0** | 347 → 150 | 56 → 38 | không → có |
| Huy + Quân | 2 → **0** | 349 → 146 | 70 → 15 | không → có |
| Pengo | 1 → **0** | 382 → 258 | 73 → 36 | không → có |
| Japan Open 2024 / 2022 | 1 → 1 / 0 → 0 | không đổi | 95 → 95 / 100 → 96 | không → có |
| Truyền hình đôi / Odense | 3 → 2 / 2 → 2 | gần như không đổi | 95 → 85 / 97 → 90 | không → có |

- Nguyên nhân tốc độ ảo: bộ bám cầu nhảy từ quả cầu nằm yên/trong tay sang quả của sân bên cạnh. Những đường bay này giờ **không hiện tốc độ** (API gửi `speed_unmeasured`) thay vì hiện số sai. Đổi lại, ở sân tập đông người số cú có tốc độ giảm mạnh (bảng trên).
- Đường live: cũng 0 cú > 300 km/h ở 3 clip sân A; 0 tốc độ tạm tính bị huỷ sau đó (5 clip).
- MVP trước là "ai có cú nhanh nhất" (nên cú 338 km/h ảo quyết định MVP); giờ tổng hợp số cú + cú nhanh nhất đã lọc + quãng đường, đánh đôi chia điểm cho cả phe.
- Tên VĐV dài (kiểm bằng mắt với 4 tên tiếng Việt dài): thanh quãng đường từng đè lên tên, thẻ tổng kết tên dính số liệu → nay rút gọn "N. T. P. Thảo" ở bảng thể lực, nhãn trên đầu, thẻ tổng kết. Hai người áo đen cùng phe đi chéo nhau (soi từng 0,15 s, giây 17–19,4): nhãn không tráo.
- Thanh số liệu và nhãn tốc độ cạnh cầu từng hiện 2 số khác nhau (139 / 124 km/h) → nay cùng một số. Vệt cầu không còn kẻ đường thẳng ngang hội trường.

### 5.4. Hiệu năng

| | Trước | Sau |
|---|---|---|
| Làm mượt quỹ đạo người (mỗi lần gọi) | 1,88 ms | **0,06 ms** (kết quả giống hệt) |
| 1 phiên 1080p 60 fps đôi, phân tích mọi khung + vẽ HUD: tốc độ | 32,2 fps | 33,8 fps (~5 %, mỗi bên đo 1 lần) |
| Phân tích mỗi khung (`push`) | 18,2 ms | 16,6 ms |
| Dò sân khi đang có phiên chạy | nạp YOLO mới mỗi lần | dùng chung một mô hình; phiên đang chạy 30,2 → 29,2 fps |

Năng lực đồng thời (1080p 60 fps đôi, thời gian thực cần 30 fps/phiên): 1 phiên **30 fps** (VRAM 1,18 GB, GPU 35 %); 2 phiên 24,3 fps; 3 phiên 15,8 fps. Nút thắt là CPU/tiến trình Python chung, không phải GPU (GPU chỉ bận 35–59 %).

### 5.5. Người thứ 4 (sân xa) bị mất tên / đổi tên khi đánh đôi (18–19/12)

**Lỗi:** ở video đánh đôi, người đứng xa camera đôi lúc bị mất tên, hoặc hai người sân xa bị đổi tên cho nhau (P3 thành P4 và ngược lại) rồi giữ sai như vậy vài giây đến vài chục giây. Hai ví dụ cụ thể (video đính kèm, mục "Video dùng để kiểm tra" bên dưới):
- `VID20261203194049.mp4`: người thứ 4 (sân xa) mất tên giây 12,7–14,1, giây 14,3 bị bắt nhầm sang người ngoài sân, đến giây 17,3 mới đúng lại.
- `VID20261203201259.mp4`: từ giây ~153, hai người sân xa (nam áo xanh, nữ áo hồng) đổi chỗ rồi đứng sát nhau ~8 s, và bị đổi tên cho nhau.

**Nguyên nhân:** phần mềm vẫn nhìn thấy người đó. Lỗi nằm ở chỗ nhận ra "người này là ai":
1. Mạng nhận diện người có sẵn phân biệt kém hai người ở xa (nhỏ, mờ, áo gần giống nhau).
2. Khi hai người đứng sát nhau, code không cho phép sửa lại tên, dù bằng chứng đã rất rõ là đang bị đổi nhầm.

**Đã làm:**
1. **Huấn luyện lại mạng nhận diện người** bằng chính video của mình (file `weights/reid_ft.onnx`, nhóm sẽ nhận riêng). Không cần ai gán nhãn: phần mềm tự học từ việc hai người cùng xuất hiện một lúc thì là hai người khác nhau.
2. **Cho phép tự sửa tên** khi hai người đứng sát nhau mà bằng chứng rất rõ.
3. **Tính vị trí chân người ở xa chính xác hơn** (tùy chọn `--perspective-height`, đang tắt mặc định).

**Video dùng để kiểm tra** (đánh đôi, 1080p 60 fps, người phát triển gửi kèm; đáp án nằm trong `eval/identity/`, 4 góc sân trong `eval/courts/`):

| Tên | File video | Đoạn dùng | Số điểm kiểm tra |
|---|---|---|---|
| A | `VID20261203194049.mp4` | giây 0–20 | 86 |
| B | `VID20261205195615.mp4` | giây 90–120 | 80 |
| C | `VID20261203201259.mp4` | giây 150–180 | 73 |

**Kết quả:** người phát triển xem tay từng đoạn video rồi ghi "người này là ai" tại 239 thời điểm, sau đó so với kết quả của phần mềm.

| Cấu hình | Tỉ lệ đúng người |
|---|---|
| Trước khi sửa | 80 % |
| Sau khi làm việc 1 + 2 | 91 % |
| Làm cả 1 + 2 + 3 | 92,5 % |

Các số trên (19/12) là **một lần chạy** mỗi cấu hình, nên phụ thuộc may rủi vào khung hình nào được chọn để phát hiện. Từ 20/12 mỗi đoạn được chạy **6 lần với 6 điểm bắt đầu khác nhau rồi lấy trung bình** (`tools/sweep_identity.py`), và chấm trên **video kết quả** (đã nối các chỗ mất ngắn), tức là đúng cái người xem thấy.

| Bản | Đúng người | Gán nhầm | Mất dấu | Lần chạy tệ nhất |
|---|---|---|---|---|
| 19/12 | 94,5 % | 3,7 % | 1,8 % | 91,1 % |
| Sáng 24/12: chỉ nhìn phần giữa thân người, nhận lại người đứng sát vạch, giữ khung khi bị che, dò kỹ nửa sân xa | 97,0 % | 2,2 % | 0,8 % | 95,6 % |
| **Bản hiện tại**: thêm 4 thay đổi bên dưới | **98,5 %** | 1,5 % | 0,0 % | **97,2 %** |

Theo từng đoạn (bản hiện tại): A 96,7 %, B 99,6 %, C 99,1 %.

**Bốn thay đổi mới nhất (24/12), nhắm vào hai lỗi chính là tráo tên và bắt nhầm người ngoài sân:**
1. **Phân biệt "bị che chân" với "đứng xa thật".** Phần lớn người ngoài bị bắt nhầm đứng cách sân 6–8 m. Máy quay đặt thấp nên đầu họ ngang đầu cầu thủ, và phần mềm tưởng đó là cầu thủ bị che mất chân. Giờ phần mềm so chiều dài vai–hông: thân nhỏ hơn hẳn nghĩa là người đứng xa.
2. **Nhớ mặt người ngoài sân.** Khoảng mỗi giây một lần, phần mềm ghi nhớ ngoại hình khán giả và người sân bên. Khi một cầu thủ bị mất dấu, ai giống người ngoài hơn giống cầu thủ thì bị loại. Nhờ vậy cầu thủ thật đứng sát vạch cũng được nhận lại nhanh hơn.
3. **Không lấy đồng đội làm "người mới vào sân"** khi một cầu thủ đi vắng.
4. **Khung giữ chỗ tự tắt** sau 0,4 giây nếu không có ai đứng che chỗ đó.

**Sửa sau khi review code (28–29/12):** 15 lỗi, điểm số giữ nguyên trong mức nhiễu (98,6 → 98,5 %). Những lỗi ảnh hưởng tới người dùng:
- Người chơi ở xa nằm gần trọn trong khung của người ở gần từng bị coi là trùng và bị xóa. Ở video Hữu Chính, P4 mất dấu khoảng 4 giây vì vậy, giờ giữ được.
- Người chơi chạm mép trái/phải khung hình, hoặc đứng ngay sau vạch cuối sân xa khi bắt đầu, từng bị bỏ qua.
- Sau khi video chuyển cảnh, phần mềm từng ngừng nhớ mặt người ngoài sân, và tính quãng đường theo góc máy của cảnh đầu.
- `--reuse` từng dùng lại kết quả cũ dù đã đổi model. Giờ tự tính lại khi bất kỳ file model nào thay đổi.
- Cài mới từng thiếu gói `onnxruntime`. Máy có GPU nhưng thiếu `onnxruntime-gpu` giờ có cảnh báo thay vì âm thầm chạy chậm.

**Kiểm tra trên video chưa dùng để chỉnh:** 5 đoạn × 1 phút (3 video trên và 2 video Hữu Chính, Huy nhỏ), so bản sáng 24/12 với bản hiện tại bằng mắt tại những chỗ hai bản khác nhau. Trên các chỗ đó không còn thấy tên nhảy sang người ngoài khi cầu thủ bị che. Ở video Hữu Chính, bản cũ tráo P1/P2 khoảng 5 giây khi hai người áo đen đi ngang nhau, bản mới giữ đúng. Đây là xem bằng mắt, không phải tỉ lệ phần trăm.

**Cần lưu ý trước khi tin con số:**
- Chỉ thử trên 3 đoạn video trên (cùng một người quay). Mới có 239 điểm kiểm tra, ít, chênh vài phần trăm coi như nhiễu. **Các cải tiến 20–24/12 được chọn bằng chính 3 đoạn này**, nên con số 98,5 % có phần "học vẹt" theo chúng; ở sân khác nên kỳ vọng thấp hơn.
- Tính năng giữ khung cũ khi bị che (`HOLD_S`) làm con số đẹp hơn thực tế một chút: người bị che nhưng đứng yên được tính là "đúng" dù phần mềm không thật sự nhìn thấy. Khung giữ này được gắn cờ (`tracker.held`) để phần hiển thị biết đó là khung giữ chỗ. Trong video kết quả, lợi ích riêng của tính năng này nhỏ (khoảng 0,4 điểm).
- Dò kỹ nửa sân xa ở mọi lần phát hiện tốn thêm khoảng 0,12 giây mỗi lần phát hiện trên CPU (gần gấp đôi thời gian của bộ phát hiện). Nếu live bị chậm, đặt `FAR_ALWAYS = 0` trong `badminton_analytics/players.py` (mất khoảng 0,7 điểm ở bản sáng 24/12; chưa đo lại ở bản hiện tại).
- Phần còn lại đang sai: đoạn A lúc khán giả đứng đông ngay sau người bị che; lúc bốn người đứng túm lại giữa hai pha; vài giây đầu khi phần mềm chưa kịp học ngoại hình cầu thủ.
- **Sân sai thì theo dõi người hỏng theo.** Hai file sân `huu_chinh_vs_double_huy.json` và `huy_nho_trung_vs_tuan_anh.json` trước đây bị đặt nhầm cho nhau, đã sửa 24/12. Khi chạy offline với `--court`, phần mềm giờ cảnh báo nếu sân không khớp vạch trong video. Nếu không chắc, bỏ `--court` để tự dò sân.
- Video A có người cầm vào máy quay ở giây 250–278. Phần mềm tự bám lại đúng sân sau đó, nhưng số liệu trong khoảng này không đáng tin.
- (Về bảng 80 → 92,5 % ngày 19/12) Phần lớn mức tăng đến từ **một lần đổi tên lớn** (đoạn C, giây ~153). Hai đoạn A và B gần như không đổi.
- Hai trong ba đoạn thuộc video mà mạng nhận diện đã được huấn luyện, nên một phần mức tăng là do "đã quen sân đó". Video chưa từng thấy (A) gần như không tốt hơn. **Chưa thử ở sân khác.**
- Các con số 91 % và 92,5 % ở trên là khi dùng mạng nhận diện mới `reid_ft.onnx`. Nếu chỉ dùng mạng cũ cộng việc 2: 89,5 % (tùy chọn 3 không giúp thêm, còn 86,6 %, chênh nhỏ coi như nhiễu). Tức là phần lớn lợi ích đến từ việc 2; mạng mới giúp thêm khoảng 1–6 điểm.
- Mặc định chưa đổi: vẫn dùng mạng cũ và tùy chọn 3 vẫn tắt. Chờ nhóm thử thêm trên video của mình. (Các cải tiến 20–24/12 là mặc định trong code, nhưng số 98,5 % đo với mạng mới `reid_ft.onnx`. Với mạng cũ, vốn là mặc định, bản hiện tại đạt **97,7 %** (lần chạy tệ nhất 95,5 %); tắt các thay đổi 1, 2 và 4 ở trên thì còn 95,4 % (tệ nhất 92,7 %). Tức là các thay đổi này có ích với cả hai mạng, còn mạng mới chỉ hơn khoảng 1 điểm.)
- Cần đủ **3 file trọng số** để ra đúng kết quả: `reid_ft.onnx`, `yolox_s_badminton_v1.onnx` và `rtmpose_s.onnx`. Thiếu `rtmpose_s.onnx` thì phần tư thế tắt ngầm, không báo lỗi và kết quả khác đi.
- Đã thử một bộ theo dõi khác (kiểu ByteTrack) nhưng kém hơn (chỉ 61 % đúng) nên **không dùng và đã xóa khỏi code**.

Chi tiết kỹ thuật (cách đo, từng thử nghiệm): `eval/identity/README.md`.

## 6. Còn cần cải thiện

Đánh dấu: ✅ đã sửa (số ở mục 5) · ◐ sửa một phần · ✗ chưa.

**6.1. Dữ liệu kiểm chứng (rủi ro lớn nhất)**
- ◐ Đã có bộ đo chuẩn 10 clip + nhãn sân tay (`tools/bench.py`, `bench/courts/`). Chưa có nhãn cú đánh, tốc độ (radar), quãng đường, loại cú.
- ✗ **Đếm cú ở sân tập đông người còn nhiều cú ảo**: soi nhanh 12 cú mẫu ở Hữu Chính (mỗi cú 1 khung hình) chỉ khoảng 3 cú trông như cú thật; bộ bám cầu "nhảy" sang quả khác 91 lần/40 s. Vì vậy tốc độ, loại cú, MVP ở các video này **chưa đáng tin**. Hướng sửa: chỉ bám quả cầu của sân mình ngay ở khâu bám cầu, cần 1–2 phút video có nhãn tay.
- ✗ Challenge vẫn chỉ kiểm trên 1 pha IN (để sau, theo yêu cầu).
- ◐ Video sân phong trào: đã đo 3 clip sân A + Pengo. Luồng RTSP: mới thử bằng camera giả (ffmpeg), chưa camera thật.

**6.2. Bắt cầu**
- ◐ Video phong trào: % khung hình thấy cầu tăng (18 → 74 %, 29 → 47 %) nhờ chỉ giữ cầu trong sân; chưa fine-tune TrackNet.
- ✗ Vài giây đầu luồng live kém hơn (ảnh nền median); clip 25 fps đổi 30 fps; cầu bị che → điểm rơi ước lượng.

**6.3. Bắt người**
- ✅ Video phong trào: theo dõi người 0–51 % → 94–96 %.
- ◐ Đánh đôi đổi tên nhầm: đã giảm rõ (98,5 % đúng người trên 3 đoạn có đáp án, mục 5.5) nhưng mới thử trên video của người phát triển. Cần thử trên video và sân khác của nhóm.
- ◐ Mặc định chưa đổi: mạng nhận diện mới (`reid_ft.onnx`) và `--perspective-height` đang để tuỳ chọn, chờ thử thêm.
- ◐ Người đứng ngoài sân (khán giả, sân bên) bị nhầm là người chơi: đã giảm rõ (24/12), còn sót khi khán giả đứng đông ngay sau lưng người bị che. Chưa cần huấn luyện lại bộ phát hiện.
- ◐ Quãng đường tính từ đáy khung người. Người ở xa từng bị cộng thêm khoảng 46 % vì khung rung vài pixel; 24/12 đã khử rung theo khoảng cách. Trong phép thử mô phỏng, trung bình người ở xa lệch khoảng 1 %, người ở gần thấp hơn khoảng 6 %. Chưa so với quãng đường đo thật; bật nhảy vẫn bị cộng thêm.
- ✗ Live đếm ít cú hơn offline ở Hữu Chính (31–33 so với 42).

**6.4. Bắt sân / góc quay / ánh sáng**
- ✅ Góc chéo/góc ngang sân phong trào: sai số 293–1 828 cm → 28–29 cm.
- ✅ Máy rung không còn bị coi là cắt cảnh (offline 9 → 0). ◐ Đường live vẫn còn 3 lần nhầm ở Huy nhỏ.
- ✅ Góc sân nằm ngoài khung hình: căn tay được + "Khớp vào vạch".
- ✗ Máy đặt quá thấp (~1 m, sân B IMG_5931/5933): chưa hỗ trợ; hệ thống giờ báo đúng là không tìm thấy sân.
- ✗ Camera pan/zoom; ánh sáng khác chưa đánh giá có hệ thống; video quay dọc mới kiểm kích thước khung hình.
- ✗ Dò sân góc bất kỳ mất 40–80 s lúc khởi động.

**6.5. Tốc độ / hiệu năng**
- ✅ Luồng đứt tự nối lại; ✅ xếp hàng khi đông; ✅ +5 % tốc độ một phiên.
- ✗ 2 phiên 1080p 60 fps đôi chưa đạt thời gian thực (24,3 fps). Hướng sửa: mỗi phiên một tiến trình / gộp lô GPU.
- ✗ Còn lại mỗi khung: chờ GPU ~5 ms, vẽ HUD ~8 ms, nén JPEG ~3 ms. CPU-only ~7 fps; chưa thử edge/server.

**6.6. Độ chính xác số liệu**
- ✅ Tốc độ vô lý > 300 km/h ở video phong trào: 7 → 0 (offline), 0 (live). ◐ Video chuyên nghiệp còn 300–396 km/h, chưa kiểm chứng (không có radar).
- ◐ Loại cú cần thời gian bay (smash/clear/drive/drop) chỉ gắn khi đo được tốc độ → ít sai hơn nhưng ít hơn (Hữu Chính 90 → 36 %).
- ✗ Challenge: kết quả chậm tới 2 s; pha sát vạch cuối sân xa hay "chưa chắc chắn"; chưa áp dụng luật ô giao cầu.

**6.7. Khác**
- ◐ YOLO11 là AGPL-3.0. Đã có đường thay thế Apache-2.0: YOLOX-s + RTMPose-s qua ONNXRuntime (mặc định khi có `weights/yolox_s.onnx`, không nạp `ultralytics`). Còn cần kiểm giấy phép của từng file weights/dữ liệu huấn luyện, và TrackNet/yolo26n-reid (nguồn tải khác) trước khi dùng thương mại.
- ✗ Chưa có đăng nhập; máy chủ có thể bị bắt mở URL tuỳ ý (SSRF) → cần đăng nhập + danh sách nguồn được phép trước khi mở ra internet.

## 7. Việc cần làm tiếp
1. **Nhóm thử trên video của mình** (nhất là sân khác, camera khác): chạy với và không có mạng mới, xem tên P1–P4 có ổn định hơn không. Lệnh:
   `badminton-analytics analyze video.mp4 --players 4 --yolo weights/yolox_s_badminton_v1.onnx --reid weights/reid_ft.onnx`
   (bỏ `--reid ...` để chạy bản cũ; thêm `--perspective-height` để thử tùy chọn 3). File `reid_ft.onnx` nhận riêng từ người phát triển, đặt vào thư mục `weights/`.
2. Nếu thấy tốt hơn thì đổi hai thứ này thành mặc định.
3. Nếu ở sân mới vẫn nhầm nhiều: huấn luyện thêm mạng nhận diện trên video của sân đó (không cần gán nhãn, hướng dẫn trong `training/README.md`).
4. Các mục ✗ ở mục 6 chưa đổi.

## 8. Cách đo lại
```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 200 > gpu.csv &
/usr/bin/time -v badminton-analytics live samples/test_japan_open_2024.mp4 --summary sum.json
badminton-analytics live "samples/test_doubles_2rallies_1080p.mp4" --players 4
badminton-analytics live samples/test_japan_open_2024.mp4 --device cpu --max-frames 300
python tools/bench.py --out bench/new.json            # đo chuẩn 10 clip (offline)
python tools/bench.py --live file --only huu_chinh    # đường live
python tools/bench.py --compare bench/base_98ed70f.json bench/new.json
```
