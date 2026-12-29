# Badminton Analytics

Phân tích trận cầu lông từ **một camera cố định**: nhãn tên + vòng elip dưới chân người chơi,
**thời gian · số cú đánh · tốc độ cầu**, **quãng đường di chuyển** từng người, **bản đồ sân**, và
**Challenge**: mỗi lần cầu chạm sân → kết luận **IN / OUT** kèm ảnh + video quay chậm làm minh chứng.
Chạy được theo hai kiểu, dùng chung một bộ thuật toán:

| | Dùng khi | Đầu ra |
|---|---|---|
| **Live** (`LiveAnalyzer`, `serve`) | tích hợp vào hệ thống phát trực tiếp | mỗi khung hình một bản tin JSON, trễ cố định ~1,3 s |
| **Offline** (`analyze_video`) | xử lý file đã quay | video có overlay + `*_stats.json` |

Tài liệu tích hợp (API Python, HTTP/WebSocket, định dạng bản tin): **[docs/INTEGRATION.md](docs/INTEGRATION.md)**.

```
Video ─┬─ court.py    vạch trắng → Hough → chọn giả thuyết khớp mô hình sân BWF → homography (mặt sân → mét)
       ├─ players.py  YOLO11n (lớp person, có sẵn COCO) → lọc trong sân → gán "slot" theo bên lưới + Hungarian
       │              (khoảng cách trên sân + histogram màu áo) → Savitzky-Golay → cộng quãng đường (m)
       ├─ shuttle.py  TrackNetV3 checkpoint chính thức (8 frame + ảnh nền median, 512×288) → heatmap → toạ độ
       │              → lọc điểm nhảy bất thường, nội suy khoảng trống ≤5 frame
       ├─ events.py   cú đánh = quỹ đạo gãy/tăng tốc đột ngột + cầu trong tầm vợt + luật luân phiên hai bên
       │              (thiếu 1 cú của đối phương → tự suy ra); tốc độ = mô hình lực cản bậc hai
       ├─ challenge.py điểm rơi của cầu → in/out so với vạch → ảnh + video minh chứng
       ├─ highlights.py chọn pha hay nhất → clip replay quay chậm có hiệu ứng, thẻ tổng kết MVP
       ├─ live.py     LiveAnalyzer: đẩy từng khung hình vào, nhận kết quả từng khung hình ra
       ├─ pipeline.py analyze_video (offline) · analyze_stream (chạy engine live trên file/URL)
       ├─ render.py   vẽ HUD (OpenCV + PIL để có dấu tiếng Việt)
       └─ server.py   dịch vụ HTTP + WebSocket và trang demo (web/index.html)
```
**Không train/fine-tune gì** – toàn bộ là model có sẵn + luật hình học/vật lý.

## Cài đặt
```bash
pip install -e ".[server,video]"      # hoặc: pip install badminton_analytics-0.9.1-py3-none-any.whl[server,video]
badminton-analytics weights           # tải yolo11n.pt + TrackNet_best.pt (kiểm tra sha256) – bỏ qua nếu đã có ./weights
```
**Máy có GPU NVIDIA:** bộ phát hiện người mặc định (YOLOX) chạy bằng ONNX Runtime, mà gói cài sẵn chỉ dùng CPU. Đổi sang bản GPU:
`pip uninstall -y onnxruntime` rồi `pip install onnxruntime-gpu` (bản khớp với CUDA của máy; hai gói không được cài cùng lúc).
Nếu quên, chương trình vẫn chạy nhưng in cảnh báo và chậm hơn nhiều.
`[server]` = FastAPI/uvicorn cho dịch vụ và trang demo; `[video]` = ffmpeg đóng gói sẵn (chỉ cần khi máy
không có `ffmpeg`, để video kết quả và video minh chứng Challenge là H.264 phát được trên trình duyệt).
Thư mục weights: tham số `--weights` → biến `BADMINTON_WEIGHTS` → `./weights` → `~/.cache/badminton_analytics/weights`.

## Trang demo
```bash
badminton-analytics serve --samples ./samples --host 0.0.0.0
      # mở http://127.0.0.1:8000
```
Chọn video mẫu / dán URL luồng (RTSP, RTMP, HLS) / tải file lên → kiểm tra vạch sân (kéo 4 góc nếu lệch)
→ **Bắt đầu phân tích**. Trang hiển thị hình có overlay, số liệu trực tiếp, bản đồ sân, danh sách cú đánh,
mục **Challenge** (bấm vào từng kết quả IN/OUT để xem video quay chậm và ảnh điểm rơi, có nút tải về),
**Thư viện Challenge** ở cuối trang (mọi kết luận đã lưu trên máy chủ trong `./badminton_data`, xem/chiếu lại hoặc xoá
bất cứ lúc nào, kể cả sau khi khởi động lại dịch vụ; đổi nơi lưu bằng `--data`),
hiệu năng và đúng bản tin JSON mà hệ thống tích hợp sẽ nhận. File được phát đúng tốc độ thật như một luồng live.
Để máy khác trong mạng xem được: thêm `--host 0.0.0.0` (dịch vụ không có xác thực – chỉ mở trong mạng nội bộ).

## Dòng lệnh
```bash
# offline – đơn: tên người gần camera ; người xa
badminton-analytics analyze tran_dau.mp4 --players 2 --names "Bình;Nam"
# offline – đôi: gần (trái,phải) ; xa (trái,phải) theo đúng vị trí nhìn thấy trên màn hình ở đầu video
badminton-analytics analyze tran_dau.mp4 --players 4 --names "Việt,Đạt;Khang,Lâm"
# cắt đoạn:  --start 30 --duration 20      chạy lại nhanh phần đếm/vẽ:  --reuse      chỉ lấy JSON:  --no-render
# minh chứng Challenge nằm ở <tên file ra>_challenges/challenge_01.jpg + .mp4 (tắt bằng --no-challenges)

# engine live trên luồng hoặc file (để thử tích hợp): mỗi dòng JSONL = một bản tin
badminton-analytics live rtsp://camera/stream --court court.json --names "Bình;Nam" --jsonl out.jsonl
badminton-analytics live tran_dau.mp4 --out live.mp4 --summary tong_ket.json --challenges minh_chung/

# dò sân một lần cho camera cố định, lưu lại để dùng cho live
badminton-analytics court tran_dau.mp4 court.json
```
`python run.py ...` vẫn chạy như cũ (tương đương `badminton-analytics analyze ...`).

Nếu log báo `low court-fit score` hoặc ảnh `*_court_check.jpg` lệch vạch: kéo 4 góc trên trang demo, hoặc
`python tools/pick_court.py tran_dau.mp4 court.json` (click 4 góc ngoài cùng, cần màn hình) → `--court court.json`.

**Yêu cầu quay:** camera cố định (tripod), đặt sau một đầu sân, hơi cao, thấy đủ 4 góc sân; 30 fps trở lên (60 fps tốt hơn).

## Loại cú đánh, Replay highlight và Tổng kết
- **Loại cú đánh** (`shot` của mỗi cú đánh): `serve` giao cầu, `smash`, `clear` phông cầu, `drop` bỏ nhỏ, `drive` tạt cầu,
  `net` lưới, `lift` đẩy cao. Đây là **quy tắc kinh nghiệm** dựa trên vị trí đánh, nơi cầu bay tới (cú đánh kế tiếp hoặc
  điểm rơi), độ cao tiếp xúc và tốc độ trung bình – không phải mô hình đã huấn luyện, và chưa được đối chiếu với nhãn
  của người. Hiện trên HUD (ô "LOẠI CÚ ĐÁNH" và gắn vào thẻ tên người đánh trong 1,5 s) và trong danh sách cú đánh.
- **Hiệu ứng smash ngay trong lúc đánh** (cả video offline lẫn hình live): đúng khung hình người chơi smash, chữ
  "SMASH!" bật lên dưới chân người đánh, hai vòng sáng và các tia lan ra trên mặt sân, vòng dưới chân đổi sang màu hổ
  phách và vệt cầu sáng đậm lên trong ~0,5 s; toàn bộ kéo dài 0,9 s. Ở chế độ live, cú smash được nhận ra kịp lúc nhờ
  nhìn trước cú đánh kế tiếp, và với cú smash ăn điểm (không ai đỡ) là nhờ nhìn trước điểm cầu chạm sân.
- **Cú đánh cuối loạt** giờ cũng có tốc độ và loại cú đánh, tính từ điểm cầu chạm sân.
- **Nhãn tốc độ bám theo quả cầu** (từ 0.9.1, cả video offline lẫn hình live): khi cú đánh có tốc độ, một ô nhỏ nối với
  quả cầu bằng một nét mảnh hiện ra và lướt theo cầu; số đếm nhanh lên giá trị thật, màu theo tốc độ (xanh nhạt dưới
  120 km/h, vàng dưới 250 km/h, cam từ 250 km/h), mờ dần sau 1,8 s hoặc khi mất dấu cầu quá 0,2 s. Nhãn tự né thẻ tên
  người chơi, thanh số liệu phía trên và mép hình. Ô "TỐC ĐỘ CẦU" ở thanh trên vẫn giữ nguyên.
- **Vẽ HUD nhanh hơn 3–4 lần** (từ 0.9.1): các ô nền, chữ và nhãn được dựng một lần rồi dán lại thay vì chuyển cả khung
  hình qua PIL mỗi lần. Đo trên máy thử: 1080p 4 người 47,0 → 12,1 ms mỗi khung; 720p 4 người 20,9 → 7,2 ms;
  720p 2 người 12,0 → 4,5 ms.
- **Replay highlight**: cú đánh đáng xem nhất được chọn theo tốc độ (nhân 1,3 nếu là smash, nhân 1,15 nếu ăn điểm) rồi
  dựng lại thành một đoạn ~7 giây: vệt chéo màu hổ phách quét vào; quay chậm 1/3, máy đẩy cận vào người đánh dưới
  vùng sáng, hạt sáng trôi, dải tên "KHOẢNH KHẮC ĐẸP NHẤT" có đường kẻ tự vẽ ra và thanh tiến độ chạy dọc mép dưới;
  quanh lúc chạm cầu người đánh để lại bóng mờ chuyển động; đúng lúc chạm cầu hình zoom giật và rung nhẹ, các đường
  tốc độ lao vào người đánh, hai vòng sáng nở ra từ người đánh và một sóng lan từ quả cầu, tên cú đánh đập vào cùng
  tốc độ; cuối cùng vệt chéo quét ra.
  - **Mỗi pha cầu một replay, chọn trên toàn bộ pha cầu** (từ cú giao cầu đến lúc cầu chạm sân), dù pha cầu dài bao
    lâu. Pha cầu chỉ có replay khi đủ 4 cú đánh trở lên hoặc cú hay nhất là smash.
  - Offline: clip nằm trong `<tên file ra>_highlights/highlight_NN.mp4` (+ ảnh `.jpg`); video kết quả được nối thêm
    replay hay nhất trong số đó cùng **thẻ tổng kết** 4 giây (`<tên file ra>_summary.jpg`). Tắt bằng `--no-highlights`.
  - Live: khi pha cầu kết thúc (có kết luận cầu chạm sân, pha cầu mới bắt đầu, hoặc hết luồng) dịch vụ dựng replay,
    lưu vào thư viện và phát bản tin `highlight`. Để không phải giữ hình của cả pha cầu (1080p tốn ~8 MB mỗi giây),
    bộ ghi chỉ giữ 6 giây hình gần nhất cùng đoạn 2 giây quanh **hai cú hay nhất tính đến lúc đó**; cú nào bị vượt
    thì hình của nó được giải phóng. Bộ nhớ vì thế dừng ở khoảng 10 giây hình (~80 MB với 1080p) bất kể pha cầu
    dài bao lâu. Replay được dựng lần lượt từng cái ở tiến trình ưu tiên thấp. Dòng lệnh: `live ... --highlights DIR`.
- **Thẻ tổng kết**: số cú đánh, số loạt đánh, thời lượng; **MVP** (nhiều điểm thắng nhất; không có kết luận điểm hoặc
  hoà thì xét người đóng góp nhiều nhất: tỉ lệ cú đánh, cú nhanh nhất, quãng đường); ba danh hiệu: chạy nhiều nhất,
  cú đánh mạnh nhất, khéo tay nhất (tỉ lệ cú bỏ nhỏ/lưới, từ 4 cú trở lên). Cùng số liệu có trong `stats["awards"]` /
  bản tin `end` (xem docs/INTEGRATION.md). Tên dài được rút gọn kiểu "N. T. P. Thảo" ở bảng thể lực và thẻ tổng kết.

## Nhiều góc máy trong một video (sân theo từng cảnh)
Video ghép nhiều pha cầu, hoặc truyền hình đổi góc máy, có vị trí sân khác nhau ở mỗi cảnh. Sau mỗi lần cắt cảnh hệ
thống kiểm tra vài khung hình đầu của cảnh mới: nếu sân đang dùng vẫn khớp với các vạch kẻ (cùng góc máy) thì giữ
nguyên; nếu không khớp thì nhận lại sân và dùng sân mới cho cảnh đó. Cảnh cận mặt hay cảnh không thấy đủ vạch thì
không đổi gì, và được thử lại với các khung hình sau (0,2 s, 1 s, 2 s, 5 s sau lần cắt).
- Offline: sân mới có hiệu lực đúng từ khung hình cắt cảnh.
- Live: việc nhận sân chạy ở luồng nền (~0,7 s với 1080p); sân mới có hiệu lực từ khung hình đầu tiên chưa chốt kết
  quả, thường trong vòng nửa giây sau lần cắt.
- Kết quả có thêm `courts`: danh sách `{frame, corners, fit}`, một mục cho mỗi vị trí máy quay.
- Camera cố định (trường hợp tích hợp live thông thường) không bị ảnh hưởng: không có cắt cảnh thì không có gì chạy.

## Đánh đôi (4 người) — trạng thái
Chạy được và giữ 30 fps ở chế độ live với 1080p trên GTX 1070 Ti, nhưng **độ chính xác chưa được đối chiếu với nhãn
của người**. Trên clip thử duy nhất (2 pha cầu, 34 giây): bốn người được theo dõi trên 85% số khung hình; live và
offline cho số cú đánh gần bằng nhau (40 và 39) nhưng lệch nhau ở khoảng 7 cú (thời điểm hoặc người đánh), tức việc
nhận cú đánh trong đánh đôi còn kém ổn định hơn đánh đơn. Tốc độ smash trên ~350 km/h chỉ là ước lượng thô ở 30 fps
(lệch một khung hình là lệch ~15%); giá trị bị chặn trên ở 450 km/h.

## Challenge (cầu trong / ngoài)
- **Điểm rơi**: sau một cú đánh, khung hình đầu tiên mà cầu đang bay nhanh bỗng dừng lại (3 khung hình sau vẫn ở
  trong vài pixel), hoặc nảy lên ở chỗ không người chơi nào với tới, rồi trong **2 giây** tiếp theo vẫn ở gần đó,
  không bay lên lại và không tụt xuống thấp hơn điểm chạm (trừ khi có người ở cạnh gạt đi). Đó là lúc chạm sân, kể cả
  khi sau đó VĐV khều/nhặt cầu. Phải chờ 2 giây vì cầu ở đỉnh một cú lốp cao, nhìn dọc theo trục camera, có thể gần
  như đứng yên cả giây rồi mới rơi tiếp. Nếu có điểm cắt cảnh hoặc hết luồng thì kết luận sớm hơn (cầu phải nằm đó
  ít nhất 0,2 s). Cầu nằm trên mặt sân nên homography cho thẳng vị trí trên sân (mét).
- **Chạm sân rồi trượt tiếp** (`kind: "skid"`): cầu đập xuống sân với tốc độ cao thường không nằm lại mà trượt/lăn
  tiếp, có khi ra khỏi sân. Điểm rơi là **lần chạm sân đầu tiên**: ở chỗ không ai với tới, cầu mất hơn nửa tốc độ
  trong một khung hình rồi chỉ chậm dần (không tăng tốc lại, không bay lên, không có cú đánh nào sau đó). Thời điểm
  chạm rơi giữa hai khung hình nên vị trí được nội suy từ quãng đường cầu đi được trong khung hình đó
  (`contact_px` = sai số của phép nội suy, cộng vào sai số chung).
- **Khi không thấy cầu nằm yên** (bị nhặt ngay, mất dấu): nếu trước đó đã thấy cầu **nảy trên sân** ở chỗ không ai với
  tới (`kind: "bounce"`) thì đó là điểm rơi, kết luận bình thường. Chỉ khi hoàn toàn không thấy cầu chạm sân mới lấy
  điểm cuối cùng nhìn thấy (`kind: "lost"`, `estimated: true`) và hiển thị kèm dấu "?".
- **Dấu "?"** chỉ xuất hiện trong hai trường hợp: khoảng cách tới vạch nhỏ hơn sai số (kết luận có thể đảo), hoặc
  điểm rơi chỉ là phỏng đoán (`lost`). Một pha thấy rõ cầu chạm sân và cách vạch xa hơn sai số luôn là IN/OUT dứt khoát.
- **Cắt cảnh** (video ghép nhiều loạt đánh từ cùng một camera) được nhận biết tự động: mỗi đoạn là một loạt đánh
  riêng, người chơi được dò lại từ đầu, không nội suy/cộng quãng đường qua điểm cắt. Đèn flash không bị coi là cắt cảnh.
- **Kết luận**: so điểm rơi với biên của nửa sân đối phương (đơn: vạch biên trong; đôi: vạch biên ngoài; chạm vạch là
  trong). Trả về `call` (`in`/`out`), `margin_m` (cách vạch gần nhất, + là trong), `line`, `uncertainty_m` và
  `confident` (= `false` khi sát vạch hơn sai số → hiển thị "IN ?" / "OUT ?"). Chưa áp dụng luật ô giao cầu.
- **Cú đánh ảo**: nếu một "cú đánh" được theo sau trong 0,5 s bởi cầu chạm sân ngay bên phía người đó, thì đó là cầu
  bay lướt qua người chơi rồi rơi chứ không phải cú đánh → cú đánh bị rút lại (sự kiện `hit_removed`) và in/out được
  xét cho người đánh trước đó. Các "cú đánh" phát sinh khi cầu đã nằm trên sân cũng bị rút lại, và cả "cú đánh" mà
  thực ra chỉ là cầu bắt đầu rơi: nó gần như đứng yên (ở đỉnh quỹ đạo hoặc trên mép lưới) rồi rơi thẳng xuống điểm
  chạm sân – đó là trọng lực chứ không phải vợt.
- **Độ bất ổn của điểm chạm** (`spread_px`): điểm rơi được đo lại trên khung hình chạm sân và hai khung hình kế tiếp;
  nếu ba phép đo lệch nhau theo hướng vuông góc với vạch thì nửa khoảng lệch được cộng vào sai số. Nhờ vậy những pha
  mà bộ theo dõi cầu bị khựng hoặc cầu nảy mạnh sẽ tự chuyển sang "chưa chắc chắn" thay vì báo sai số nhỏ giả tạo.
- **Minh chứng**: ảnh khung hình lúc cầu chạm sân (đánh dấu điểm rơi, phóng to, hình chiếu từ trên xuống 3 × 3 m,
  kết luận) và video quay chậm 1/3 từ 1,5 s trước đến 0,8 s sau, kết thúc bằng ảnh kết luận.
- **Độ chính xác – ba bước, mỗi bước bỏ đi một nguồn sai số.**
  1. *TrackNet thô*: định vị trên ảnh 512×288 (1 ô = 2,5 px ở 720p, 3,75 px ở 1080p).
  2. *Đo lại trên khung hình gốc* (`refined`): tách quả cầu khỏi nền sân, lấy **mép dưới** của nó (chỗ chạm sân, cũng
     là điểm cuối của vệt nhoè chuyển động) chính xác tới phần mười pixel.
  3. *Đo trực tiếp tới vạch sơn trên ảnh* (`method: "line"`): tâm vạch thật được khớp dưới 1 pixel từ hàng chục lát cắt
     ngang vạch trên ảnh nền ngay cạnh điểm rơi, rồi đo khoảng cách bằng pixel (`margin_px`) từ mép dưới quả cầu tới
     mép ngoài của vạch. Sai lệch hiệu chỉnh sân và méo ống kính **không còn ảnh hưởng** (chỉ còn hệ số quy đổi px → cm).

  Sai số (`uncertainty_m`) của bước 3 = sai số pixel (0,5 px cho mép quả cầu + sai số khớp vạch) quy ra cm theo hướng
  vuông góc với vạch, kết hợp với 1,3 cm bán kính đầu cầu (không phân giải được phần nào của đế cầu chạm sân).
  Khi **ảnh quả cầu chạm ảnh của vạch** (`on_line`), trắng đè lên trắng nên không tách được mép: sai số pixel được lấy
  là 1,5 px. Với góc máy của clip `test_jo2022_singles.mp4` (720p):

  | Vạch đang xét | 1. TrackNet thô | 2. Đo lại + mô hình sân | 3. Đo tới vạch thật | 3. khi cầu chạm vạch |
  |---|---|---|---|---|
  | Vạch biên dọc, sân gần | ±3,3 cm | ±2,5 cm | **±1,4 cm** (0,5 px) | ±2,1 cm |
  | Vạch cuối sân gần | ±8,2 cm | ±5,2 cm | **±2,0 cm** (0,5 px) | ±4,9 cm |
  | Vạch cuối sân xa | ±15,3 cm | ±9,3 cm | khoảng ±3,3 cm (tính, chưa thử) | khoảng ±9 cm (tính) |

  Phần còn lại là giới hạn vật lý của hình: ở 720p quả cầu chỉ rộng ~5 px, 1 px ngang ≈ 1 cm và 1 px dọc sân ≈ 3 cm
  (sân gần) đến ≈ 6 cm (cuối sân xa); đầu cầu rộng 2,6 cm. Muốn thấp hơn nữa phải có **nhiều pixel hơn trên quả cầu**:
  quay 1080p/4K (sai số pixel giảm theo tỉ lệ), 60 fps trở lên với màn trập nhanh, camera cao hơn, hoặc thêm camera
  nhìn dọc theo vạch cuối sân. Phần mềm không tạo ra được chi tiết mà cảm biến không ghi lại.
- **Đây vẫn là ước lượng từ một camera, không phải hệ thống mắt thần nhiều camera tốc độ cao**; con số sai số là ước tính
  hình học, chưa được đối chiếu với phép đo thực tế nào. Chỉ nên dùng để tham khảo/xem lại.

## Kết quả kiểm chứng

### Bản đóng gói này (đo trên GTX 1070 Ti + 6 nhân CPU, clip mẫu 1080p 30 fps dài 16 s, đánh đơn)
| Hạng mục | Cách kiểm | Kết quả |
|---|---|---|
| Offline sau khi đóng gói | So với script gốc trên cùng clip (CPU và GPU), dò người mọi khung hình (`detect_fps=0`) | Giống hệt: 19/19 cú đánh cùng khung hình, cùng tốc độ, quãng đường 28,40 m / 41,03 m, quỹ đạo cầu lệch 0 px |
| Live so với offline | Đẩy từng khung hình qua `LiveAnalyzer`, trễ 1,3 s | 19/19 cú đánh cùng khung hình và người đánh; tốc độ lệch ≤ 0,12 km/h; quãng đường lệch < 0,01 m (đo khi dò người mọi khung hình; ở mặc định 5 lần/giây test tự động vẫn xác nhận 19/19 cú trùng khung hình, quãng đường lệch < 0,2 m) |
| Giảm độ trễ live | Trễ 1,0 / 0,8 / 0,6 s | Vẫn 19/19 cú đánh trên clip này; quãng đường lệch ≤ 0,01 m |
| Tốc độ `LiveAnalyzer` | 1080p, GPU | 17,7 ms/khung hình (≈ 56 fps); khung hình thường 11 ms, mỗi 8 khung hình có một nhịp ~60 ms (TrackNet). Số đo khi còn dò người mọi khung hình – xem dòng "Dò người 5 lần/giây" |
| Dò người 5 lần/giây (mặc định mới) | Bốn clip mẫu, so mặc định với `detect_fps=0` (dò mọi khung hình); tài nguyên đo bằng live phát đúng 30 fps thật, 450 khung hình đầu, 1080p | **Đơn** (3 clip, 77 cú đánh): 73/77 cú trùng đúng khung hình và người đánh, 76/77 trong ±2 khung hình (1 cú lệch 3 khung hình), cùng 7/7 kết luận in/out, tốc độ lệch trung vị 1–2 km/h (90 % cú ≤ 31 km/h, tối đa 39 km/h), quãng đường −4,6 % … +2,1 %. Khung người lệch trung vị 1–2 px, 95 % khung hình ≤ 8 px (vòng tròn dưới chân vẫn bám chân VĐV khi lao người). Tài nguyên (clip đơn): GPU 35 % → 20 %, 20,8 → 12,9 ms/khung hình (tối đa 48 → 77 fps), CPU 89 % → 72 % một nhân, VRAM không đổi (~1 GB – do kích thước model, không do số lần chạy). **Đôi** mặc định 10 lần/giây: 38/39 cú trùng, tốc độ lệch ≤ 5 km/h, quãng đường ±0,5 %; ở 5 lần/giây 4/39 cú khác (2 cú bị gán sang phe kia) nên không dùng làm mặc định. Vì hai người cùng phe hay che nhau, bộ dò thực tế chạy ~18–20 lần/giây, tiết kiệm ít (22,1 → 19,5 ms/khung hình) |
| Dịch vụ `serve` | 1 phiên, kèm vẽ preview 720p | Giữ đúng 30 fps thời gian thực, tối đa ≈ 45–50 fps |
| Offline trên CPU | 6 nhân, không GPU | ≈ 6 fps → **không đủ cho live**, cần GPU |
| Challenge trên pha rơi thật | `test_jo2022_singles.mp4` (720p, 35 s): loạt đánh kết thúc khi cầu rơi sát vạch biên dọc bên trái, cạnh VĐV phía gần; soi từng khung hình phóng to | Bắt đúng khung hình chạm sân (992), kết luận **IN, cách mép ngoài vạch biên dọc 16,65 px = 17,3 cm, sai số ±1,4 cm** (đo trực tiếp tới vạch thật; ban đầu là ±8 cm) – khớp với hình phóng to 10×; bản live (qua bộ đệm JPEG) lệch < 0,5 cm so với offline; offline và live cho cùng kết quả; "cú đánh" ảo ở khung hình 988 được rút lại (27 cú đánh thật) |
| Challenge trên clip 6 loạt đánh | `test_6rallies_odense.mp4` (720p, 41 s, 6 loạt đánh ghép nối, mỗi loạt kết thúc bằng cầu chạm sân); soi từng loạt trên hình | Lần chạy đầu chỉ bắt 2/6 và mất dấu VĐV phía xa sau lần cắt cảnh thứ ba. Sau khi sửa: nhận đủ 5 điểm cắt cảnh, hai VĐV được theo dõi 100% / 99,8%, **6/6 pha chạm sân với kết luận khớp hình**: IN trong vạch biên dọc 52 cm (nảy rồi trượt), IN trong vạch cuối sân 87 cm (chạm sân rồi trượt ra ngoài – bản đầu lấy nhầm điểm cuối đoạn trượt nên báo OUT, người dùng phát hiện), OUT ngoài vạch cuối sân xa 42 cm ±26 cm (cầu chạm sân rồi trượt thêm ~0,5 m; bản trước đo nhầm do ảnh nền bị chân VĐV che nên chỉ ra "OUT ?"), OUT dài 0,52 m, OUT ngang 1,33 m, và lỗi **không qua lưới** ở loạt 6 (VĐV phía xa đỡ cầu sát mép lưới, cầu bật lên rồi rơi lại bên sân mình, cách lưới 36 cm; khớp với tỉ số 7-1 → 7-2 trên hình. Bản đầu tưởng lúc cầu bắt đầu rơi là một cú đánh của VĐV phía gần nên báo IN – người dùng phát hiện). Bản live bắt được 5/6 (sót pha ước lượng đầu tiên). Hai clip cũ giữ nguyên kết quả |
| Challenge trên pha rơi vẽ tay | Clip mẫu **nối thêm một pha cầu rơi vẽ tay** (2 biến thể: vẽ rơi trong vạch biên 16 cm và ngoài vạch 29 cm) | Bắt đúng khung hình chạm sân, đo được trong 17 cm / ngoài 26–27 cm (vị trí lệch ≤ 3 cm so với điểm vẽ), kết luận đúng IN/OUT ở cả offline và live; không báo nhầm lần nào trong 19 + 27 cú đánh thật của hai clip |
| Thư viện Challenge | Chạy một phiên, mở trang trong trình duyệt mới không có phiên nào | Challenge đã lưu hiện trong thư viện và phát lại được video; xoá qua API/trang hoạt động |
| Đo lại điểm rơi | Ảnh thử có quả cầu vẽ ở vị trí lẻ pixel biết trước | Mép dưới lệch ≤ 0,15 px theo ngang, ~0,3 px theo dọc |
| Đo tới vạch thật | Ảnh thử 720p vẽ từ mô hình sân, có vạch 4 cm và quả cầu rộng 5 px ở khoảng cách biết trước (8 trường hợp), kể cả khi cố tình làm lệch hiệu chỉnh sân 3 px | Cầu cách xa vạch: lệch 0,0–0,7 cm (vạch biên dọc 0,0–0,2 cm), hiệu chỉnh lệch 3 px không đổi kết quả (< 0,2 cm). Cầu chạm vạch: lệch 0,3–1,4 cm (biên dọc), 2–4,6 cm (cuối sân) – luôn nằm trong sai số được báo, và không có kết luận "chắc chắn" nào sai |
| Tốc độ hiện ngay tại cú đánh (live) | Hai clip mẫu, đo độ trễ giữa khung hình của cú đánh và bản tin đầu tiên có tốc độ | Trước: trễ đúng bằng thời gian bay (trung vị 0,9–1,1 s, tối đa 1,6–2,1 s). Nay: trung vị 0 s, 67–78% số cú có tốc độ ngay tại khung hình đánh, tối đa ~1,05 s. Giá trị tạm tính trùng giá trị chính thức (< 1 km/h) ở 30/42 cú, còn lại lệch 1–6 km/h, một cú lệch 18 km/h |
| Sẵn sàng cho 60 fps | Cho bộ phân tích chạy các khung hình 1080p với khai báo luồng 60 fps (chỉ đo tốc độ xử lý; **chưa có clip 60 fps thật để kiểm độ chính xác**) | Trước tối ưu ~53 fps (không đủ thời gian thực); sau đó ~72 fps: chỉ tính lại phần đuôi cửa sổ trượt, thu nhỏ ảnh chạy nền, và dò người ~30 lần/giây (ở 60 fps là mỗi 2 khung hình; nay mặc định 5 lần/giây = mỗi 12 khung hình, chưa đo lại ở 60 fps). Kết quả trên clip 30 fps vẫn trùng khít offline |
| Loại cú đánh, replay, tổng kết | Ba clip mẫu, offline và live qua server | Mọi cú đánh có cú kế tiếp hoặc điểm rơi đều được gán loại; replay của pha hay nhất được dựng và nối vào cuối video kèm thẻ tổng kết; live trên clip 6 loạt đánh dựng 3 replay (2 smash 340 và 300 km/h, 1 cú 388 km/h) và vẫn giữ 29,6 fps. **Nhãn loại cú đánh chưa được đối chiếu với nhãn của người** |
| Hiệu ứng smash lúc đang đánh (live) | Chạy engine live trên ba clip mẫu, so khung hình hiệu ứng bật với khung hình cú smash | 7/7 cú smash bật hiệu ứng đúng ngay khung hình đánh (kể cả cú ăn điểm không ai đỡ), không cú nào bật nhầm; vẽ hiệu ứng tốn thêm ~2 ms mỗi khung hình 720p |
| Replay live chọn đúng pha hay nhất của cả pha cầu | Chạy engine live trên ba clip, so cú được chọn với cú hay nhất tính trên toàn bộ pha cầu | Khớp 6/6 pha cầu có replay, kể cả pha cầu 29 giây mà cú hay nhất nằm ở giây 2,6 (bản trước bỏ sót); nhiều nhất 10,1 giây hình được giữ |
| Sân theo từng cảnh | Clip đánh đôi ghép từ hai trận (hai góc máy lệch nhau tới 81 px) | Trước: cảnh hai dùng sân của cảnh một, vị trí người ở nửa sân xa sai tới 3 m. Sau: sân cảnh hai được nhận lại (độ khớp 0,97), offline từ đúng khung hình cắt, live sau 14 khung hình. Clip 6 loạt đánh (cùng một góc máy) không đổi sân, kết quả giữ nguyên |
| Tối ưu tài nguyên đợt 2 | `serve` phát đúng 30 fps, 1 phiên có người xem preview; so với đợt 1 | 1080p: CPU 81 → 66 %, GPU 12 → 16 %; 720p: CPU 113 → 96 %, GPU 17 → 19 %; không ai xem preview: CPU 1080p 85 → 61 %; 2 phiên 1080p: CPU 158 → 119 %, GPU 22 → 29 %, 0 lần đứng hình > 100 ms. RAM không còn tăng theo số phiên (5 phiên liền: ổn định ~1,5 GB; trước đó tăng dần tới 3,7 GB). Cú đánh, in/out, cắt cảnh, quãng đường **giống hệt** đợt 1 trên 4 clip (ảnh vào TrackNet trùng từng pixel) |
| Test tự động | `pytest` | 86 test đạt (logic streaming, suy luận cú đánh, Challenge, live ≡ offline, API dịch vụ) |

Lưu ý: các phép so sánh live ↔ offline mới chỉ chạy trên **một clip truyền hình 16 s, một loạt đánh**. Chưa thử trên
luồng RTSP thật, trận dài nhiều loạt đánh, hay video sân phong trào. **Challenge mới được kiểm trên đúng một pha cầu
rơi thật** (kết quả IN, ở sân gần) – chưa có pha OUT thật, pha rơi ở cuối sân xa, hay pha sát vạch nào được kiểm chứng.
Trên clip thứ hai, bản live khởi động nguội còn bắt thêm cú giao cầu ở khung hình 21 mà bản offline bỏ sót.

### Kết quả của bản script gốc (CPU 2 nhân, giữ nguyên từ README cũ)
| Hạng mục | Cách kiểm | Kết quả |
|---|---|---|
| Theo dõi cầu | So với nhãn từng frame (clip TrackNet 00003, 1.039 frame), dung sai 4 px @512×288 như paper | **Accuracy 97,2% · Precision 98,2% · Recall 98,7% · F1 0,985** (paper: 97,51%) |
| Hiệu chỉnh sân | Chồng mô hình sân lên ảnh | 2/3 clip khớp hoàn hảo (score 1,00); 1 clip camera thấp bị lưới che vạch xa → cần nhập tay |
| Đếm cú đánh | Soi ảnh từng cú (2 clip, 16 s và 35 s) | **19/19 và 28/28 cú hợp lý**, 2 cú bị sót được luật luân phiên tự bù đúng; thời điểm lệch ±4 frame |
| Quãng đường | Đổi cửa sổ làm mượt 0,2–1,2 s | Dao động **±25%** (người ở sân xa nhạy hơn: 28 px/m so với 42 px/m) – không có ground truth |
| Tốc độ cầu | Không có radar | Giá trị 40–360 km/h, smash 240–360 km/h nằm trong khoảng hợp lý của thi đấu đỉnh cao; **chỉ là ước lượng** |

## Giới hạn đã biết
- **Tốc độ cầu là ước lượng**: dùng khoảng cách 3D giữa 2 điểm đánh liên tiếp + thời gian bay, giải mô hình
  lực cản `v0 = (e^{ks} − 1)/(kT)`, `k = g/v_t²`, `v_t = 6,7 m/s`; bỏ qua trọng lực → đúng hơn cho đập/drive,
  **đánh giá thấp cú lốp/phông cao**. Lệch 2 frame thời điểm đánh có thể làm sai 15–30%.
- **Live**: kết quả của một khung hình có sau ~1,3 s. Tốc độ của một cú đánh cần cú kế tiếp (quãng đường + thời gian
  bay); để không phải hiện chậm một nhịp, bản live nhìn trước các cú đánh chưa được xác nhận và gắn tốc độ **tạm tính**
  (`speed_provisional`) ngay vào cú đánh – với các pha bay dưới ~1 s thì có ngay trong bản tin báo cú đánh – rồi thay
  bằng giá trị chính thức sau (`hit_update`). Pha bay dài hơn (lốp, phông) vẫn tới chậm tối đa ~1 s; đặt `latency_s=2.0`
  thì ~89% số cú có tốc độ ngay tại khung hình đánh. Ảnh nền cho TrackNet là median trượt của luồng nên vài giây đầu có thể kém hơn.
  Phải đưa vào **mọi khung hình theo đúng thứ tự** (không bỏ khung hình); nếu máy xử lý chậm hơn tốc độ nguồn
  thì độ trễ sẽ tăng dần – khi đó giảm `detect_fps` hoặc dùng GPU mạnh hơn. Luồng bị ngắt thì phiên kết thúc
  (chưa tự kết nối lại).
- **Challenge**: xem mục riêng ở trên. Thêm: kết quả tới chậm hơn cú chạm sân tới 2 s + độ trễ live; cầu rơi bị
  người chơi che khuất, hoặc bị nhặt/đánh đi ngay, có thể bị bỏ sót hoặc chỉ ra điểm rơi ước lượng; ở cuối sân xa với
  hình 720p mỗi pixel là ~6 cm nên các pha sát vạch cuối sân thường chỉ ra được "chưa chắc chắn"; cầu rơi
  trùng vị trí người chơi trên hình được gắn cờ `on_player` (có thể là bắt cầu bằng tay) và coi là chưa chắc chắn.
- TrackNetV3 được train trên video truyền hình; với góc quay điện thoại ở sân phong trào (góc chéo, nền tối/đèn chói)
  độ chính xác có thể giảm mạnh → khi đó cần gán nhãn vài nghìn frame để fine-tune (xem repo TrackNetV3).
- Đánh đôi (`--players 4`) đã có code nhưng **chưa được kiểm chứng trên video thật**; hai người cùng đội
  đi chéo nhau có thể bị đổi nhãn.
- Không xử lý camera di chuyển hay cảnh quay từ góc khác (replay); cắt cảnh giữa các loạt đánh của **cùng một camera**
  thì được. Sân phải được hiệu chỉnh lại nếu camera bị xê dịch. Cả ba clip mẫu đều là hình 25 fps chuyển sang 30 fps
  (cứ 6 khung hình lặp một khung), làm cầu "khựng" một nhịp và đôi khi sinh cú đánh ảo giữa không trung; nguồn quay
  trực tiếp 30/60 fps không gặp chuyện này.
- Quãng đường tính từ điểm chân (đáy bbox): bật nhảy/lunge làm số liệu bị cộng thêm.

## Giấy phép của các thành phần bên thứ ba – cần xem trước khi đưa vào sản phẩm thương mại
- **Ultralytics YOLO11 (code + weights `yolo11n.pt`): AGPL-3.0.** Dùng trong dịch vụ thương mại/đóng mã nguồn cần
  mua Enterprise License của Ultralytics, hoặc thay bộ phát hiện người bằng model có giấy phép thoáng hơn:
  truyền `detector=` (hàm `frame_bgr -> (boxes_xyxy, confidences)`, nhận cả khung hình) vào `LiveAnalyzer` / `analyze_video`.
- **TrackNetV3** (kiến trúc + checkpoint): MIT. File weights được tải từ một bản mirror trên GitHub của checkpoint
  chính thức (link Google Drive gốc ghi trong `badminton_analytics/models.py`), có kiểm tra sha256.
- **DejaVu Sans Bold** (font đi kèm cho HUD): DejaVu Fonts License.
- Video mẫu trong `samples/` là hình truyền hình của giải đấu – chỉ để thử nội bộ, **không nằm trong gói gửi đi**.

## Phát triển
```bash
pip install -e ".[server,video,dev]"
pytest                     # test nhanh luôn chạy; test end-to-end cần weights/ và samples/
python tools/eval_shuttle.py VIDEO LABELS.csv --ckpt weights/TrackNet_best.pt   # đo độ chính xác theo dõi cầu
```
