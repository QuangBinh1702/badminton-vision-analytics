# Tích hợp Badminton Analytics vào hệ thống live

Có hai cách, cho ra cùng một dữ liệu:

| Cách | Khi nào dùng |
|---|---|
| **A. Thư viện Python** (`LiveAnalyzer`) | Hệ thống của bạn đã có khung hình trong tiến trình Python (OpenCV, GStreamer, PyAV…) |
| **B. Dịch vụ HTTP + WebSocket** (`badminton-analytics serve`) | Hệ thống viết bằng ngôn ngữ khác, hoặc muốn tách thành một service riêng kéo luồng RTSP/RTMP/HLS |

Yêu cầu chung: camera **cố định**, đặt sau một đầu sân, thấy đủ 4 góc; ≥ 30 fps; GPU NVIDIA cho thời gian thực
(GTX 1070 Ti, luồng 1080p 30 fps, mặc định dò người 5 lần/giây: ≈ 77 fps tối đa, 12,9 ms/khung hình; CPU 6 nhân chỉ ≈ 6 fps).

**Video giữ nguyên fps, chỉ phần dò người chạy thưa.** Mỗi khung hình của nguồn vẫn được đưa vào và vẫn có một bản tin/khung
hình đầu ra. Bộ dò người (YOLO, phần tốn GPU nhất: ~10,8 ms/lần ở 1080p) chỉ chạy `detect_fps` lần mỗi giây – mặc định
**5 với đánh đơn, 10 với đánh đôi** – vị trí và khung người ở các khung hình giữa được nội suy (đường cong PCHIP, rồi làm
mượt) nên chuyển động trên overlay vẫn mượt. Bộ dò còn tự chạy thêm ở các khung hình giữa khi dễ nhầm người: lúc mới bắt
đầu/sau cắt cảnh, khi mất dấu một người, và (đánh đôi) khi hai người cùng phe che nhau. **Cầu (TrackNet) vẫn được theo
dõi trên mọi khung hình**: cầu bay 300 km/h đi ~3 m giữa hai khung hình 5 fps, và TrackNet cần 8 khung hình liền nhau –
chạy thưa sẽ mất cú đánh, tốc độ và điểm rơi. TrackNet vốn đã rẻ (một lượt cho 8 khung hình, ~4,4 ms/khung hình).
`detect_fps=0` = dò người mọi khung hình như trước.

Hình preview của `serve` (`preview.mjpg`) được phát đều theo nhịp video, chậm hơn bản tin WebSocket 0,25 s
(`PREVIEW_CUSHION_S`). Lý do: thời gian xử lý từng khung hình không đều – khung có cả YOLO lẫn TrackNet tốn > 100 ms,
và khi tiến trình rảnh nhiều thì CPU tự hạ xung (đo được 800–2400 MHz thay vì 3800 MHz) làm mỗi lần dò chậm gấp 2–3 lần.
Nếu đẩy hình ra ngay khi có kết quả thì hình sẽ đứng rồi giật; bộ đệm 0,25 s hấp thụ phần dao động đó.
`perf.preview_dropped` đếm số khung hình preview bị bỏ vì vẽ không kịp.

**Chọn cách nhúng (720p, 30 fps, mỗi người xem):**

| Cách | Đường truyền | Khi nào |
|---|---|---|
| Chỉ WebSocket, app tự vẽ lên video của app | ≈ 0,17 Mbps | app đã có sẵn video; rẻ nhất, server không phải vẽ/nén |
| `preview.mp4` (H.264) | ≈ 2,5 Mbps | muốn hình vẽ sẵn; phát qua MediaSource, mẫu: `playPreview` trong `web/index.html` |
| `preview.mjpg` | ≈ 36 Mbps | dự phòng cho thiết bị không có MediaSource |

Tiết kiệm tài nguyên khác (không đổi kết quả phân tích):
- **CPU ngủ khi chờ GPU** (`cudaDeviceScheduleBlockingSync`): mặc định CUDA quay vòng chờ, mỗi lượt TrackNet giữ
  100 % một nhân suốt ~32 ms; nay ~7 ms CPU, chậm thêm ~1 ms. Tắt bằng `BADMINTON_CUDA_SPIN=1`.
- **Thu nhỏ khung hình trên GPU** (`NetPrep`): ảnh 512×288 cho TrackNet và ảnh 160×90 cho bộ phát hiện cắt cảnh được
  tính trên GPU với đúng trọng số `cv2.INTER_AREA` – ảnh vào TrackNet giống OpenCV **từng pixel** (bản xấp xỉ bằng
  chế độ "area" của PyTorch từng làm đổi một kết luận in/out nên đã bị loại). CPU 11 → 2 ms/khung hình ở 1080p, GPU
  thêm ~1,5 ms. Kích thước khung hình lạ (không chia khối được) tự dùng OpenCV. Tắt bằng `BADMINTON_GPU_PREP=0`.
- **Preview chỉ được vẽ khi có người xem** `preview.mp4` hoặc `preview.mjpg` (tiết kiệm ~10 ms CPU/khung hình ở 1080p khi chỉ dùng API).
- **Giải phóng RAM khi phiên kết thúc**: bộ đệm JPEG của Challenge/replay được thả ngay và heap được trả về hệ điều
  hành; trước đây RAM của server tăng 100–400 MB sau mỗi phiên.
- Đã thử và **không dùng**: nén JPEG bằng GPU (nvjpeg – ảnh 1080p lớn gấp ~7 lần, tốn thêm RAM cho bộ đệm),
  YOLO ảnh 640 (mất ~21 % số người phát hiện được), cuDNN benchmark (không nhanh hơn).

---

## 1. Khái niệm cần biết trước

**Độ trễ cố định.** Kết quả của khung hình `N` được trả ra khi khung hình `N + latency_frames` đi vào
(mặc định `latency_s = 1.3` → 39 khung hình ở 30 fps). Lý do: làm sạch quỹ đạo cầu, làm mượt vị trí và xác nhận
cú đánh cần nhìn thấy một chút tương lai. Hai cách dùng:
- *Overlay khớp từng khung hình*: phát hình trễ đúng `latency_frames` khung hình (gắn chính khung hình vào `tag`
  khi `push`, nó được trả lại cùng kết quả).
- *Chỉ hiển thị số liệu* (số cú đánh, tốc độ, quãng đường): phát hình không trễ, số liệu cập nhật chậm ~1,3 s.

**Toạ độ.**
- *Ảnh*: pixel của khung hình gốc, gốc trên-trái.
- *Sân* (`court_xy`): mét. `x` ngang sân 0 → 6,10 (trái → phải theo hướng camera nhìn), `y` dọc sân 0 → 13,40
  (0 = vạch cuối sân phía xa, 13,40 = vạch cuối sân phía gần camera), lưới ở `y = 6,70`.

**Slot người chơi.** Đơn: slot 0 = người gần camera, slot 1 = người xa. Đôi: 0, 1 = phía gần (trái, phải lúc bắt đầu),
2, 3 = phía xa (trái, phải). `names` theo đúng thứ tự slot. Người chơi đổi sân giữa các ván → tạo phiên/analyzer mới.

**Sân.** 4 góc ngoài cùng (vạch biên đôi) trên ảnh, theo thứ tự: xa-trái, xa-phải, gần-phải, gần-trái.
Với camera cố định nên hiệu chỉnh **một lần** rồi lưu lại:
```bash
badminton-analytics court mau_tu_camera.mp4 court.json      # tự dò, kèm ảnh court_check để soát
```
hoặc kéo 4 góc trên trang demo rồi chép `court_corners` từ bản tin `hello`.

---

## 2. Cách A – thư viện Python

```python
import cv2
from badminton_analytics import LiveAnalyzer, LiveRenderer, load_models

cap = cv2.VideoCapture("rtsp://camera/stream")
fps = cap.get(cv2.CAP_PROP_FPS) or 30
size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

live = LiveAnalyzer(size, fps, court="court.json", players=2, names=["An", "Bình"],
                    models=load_models("weights"))          # device="cuda" tự chọn khi có
hud = LiveRenderer(live)                                     # tuỳ chọn: vẽ overlay sẵn có

while True:
    ok, frame = cap.read()
    if not ok:
        break
    update = live.push(frame, timestamp=pts, tag=frame)      # None trong latency_frames khung hình đầu
    if update is None:
        continue
    publish(update.to_dict())                                # JSON cho phần còn lại của hệ thống
    out = hud.draw(update.tag, update)                       # khung hình (đã trễ) + overlay
for update in live.flush():                                  # cuối luồng: các khung hình còn lại
    publish(update.to_dict())
```

Điểm cần lưu ý:
- `push` phải nhận **mọi khung hình, đúng thứ tự**. Thời gian mỗi lần gọi (GTX 1070 Ti, 1080p): ~11 ms, và cứ 8
  khung hình có một lần ~60 ms (TrackNet chạy theo cửa sổ 8 khung hình). Nếu vòng lặp bắt hình của bạn không chịu
  được nhịp 60 ms thì gọi `push` trong một luồng riêng với hàng đợi nhỏ (xem `server.py`).
- `LiveAnalyzer` không an toàn khi gọi từ nhiều luồng cùng lúc; mỗi luồng video dùng một đối tượng riêng.
  `load_models()` dùng chung TrackNet giữa các analyzer và tạo một YOLO riêng cho mỗi lần gọi.
- Bộ nhớ không tăng theo thời gian (cửa sổ trượt `history_s = 10` giây).

Tham số của `LiveAnalyzer`:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `frame_size`, `fps` | – | kích thước và tốc độ khung hình thật của luồng |
| `court` | – | `Court`, 4 góc, chuỗi `"x,y,…"` hoặc đường dẫn JSON |
| `players`, `names` | 2, `P1…` | 2 = đơn, 4 = đôi |
| `latency_s` | 1.3 | độ trễ kết quả; có thể giảm tới ~0,5 s, đổi lại vài cú đánh có thể khác so với offline |
| `detect_fps` | 5 (đơn) / 10 (đôi) | số lần dò người mỗi giây; khung hình giữa được nội suy. `0` = mọi khung hình. Ở 5 fps: cùng cú đánh/người đánh/kết luận in-out như dò mọi khung hình trên các clip mẫu đánh đơn, quãng đường thấp hơn ~2–5 % |
| `player_stride` | theo `detect_fps` | dò người mỗi N khung hình (ghi đè `detect_fps`); bị giới hạn ≤ `latency_frames − 9` để khung hình không bị chốt trước lần dò kế tiếp |
| `background` | median trượt | ảnh nền 288×512 RGB cố định cho TrackNet (ví dụ ảnh sân trống) |
| `detector` | YOLOX-s (YOLO11n nếu thiếu `onnxruntime`) | hàm `frame_bgr -> (boxes_xyxy (N,4), conf (N,))` của bạn, nếu muốn thay model phát hiện người. Hàm nhận **cả khung hình** và trả toạ độ trên khung hình đó. Nếu đặt thuộc tính `court_crop = True`, hàm chỉ nhận phần ảnh quanh sân và trả toạ độ trên phần ảnh đó (nhanh hơn, người ở xa to hơn) |
| `models`, `weights`, `device` | tự nạp | dùng lại model đã nạp / thư mục weights / `"cuda"`, `"cpu"` |

Minh chứng Challenge (ảnh + video cho mỗi lần cầu chạm sân):
```python
from badminton_analytics import ChallengeRecorder
rec = ChallengeRecorder(live, "challenges/", on_ready=lambda ld: publish_challenge(ld))   # ld có thêm "image", "video"
...
update = live.push(frame, tag=frame)
if update:
    rec.feed(update.tag, update)       # đưa đúng khung hình của update đó
...
rec.close()                             # cuối luồng
```
`ChallengeRecorder` giữ vài giây khung hình gần nhất dạng JPEG (~50 MB với 1080p) và dựng minh chứng trong luồng nền.
Không cần minh chứng thì bỏ qua lớp này: sự kiện `landing` trong `update.events` vẫn có đủ kết luận in/out.

Hàm tiện ích: `Court.detect(frames) -> (court, score)`, `live.seed_background(frames)` (cho ảnh nền một khởi đầu
tốt từ các khung hình đã có), `live.summary()` (tổng kết đang chạy), `live.hits` (mọi cú đánh tới giờ).

Chạy thử engine live trên file, không cần viết code:
```bash
badminton-analytics live tran_dau.mp4 --jsonl updates.jsonl --out live.mp4
```

---

## 3. Cách B – dịch vụ HTTP + WebSocket

```bash
badminton-analytics serve --host 0.0.0.0 --port 8000 --samples ./samples
```
Minh chứng Challenge được lưu vào `--data` (mặc định `./badminton_data/challenges/<phiên>/<lượt>/`, mỗi Challenge gồm
`.jpg`, `.mp4`, `.json`); dịch vụ không tự xoá, hãy dọn thư mục này theo nhu cầu.
Dịch vụ **không có xác thực** – đặt sau reverse proxy / trong mạng nội bộ. Tài liệu OpenAPI tự sinh ở `/docs`.

| Method | Đường dẫn | Việc |
|---|---|---|
| `POST` | `/api/sessions` | tạo phiên phân tích cho một nguồn video |
| `GET` | `/api/sessions/{id}` | trạng thái + tổng số liệu hiện tại |
| `DELETE` | `/api/sessions/{id}` | dừng phiên |
| `WS` | `/api/sessions/{id}/ws` | luồng bản tin JSON (mỗi khung hình một bản tin) |
| `GET` | `/api/sessions/{id}/preview.mjpg` | hình có overlay (MJPEG, ~36 Mbps ở 720p – chỉ để dự phòng) |
| `GET` | `/api/sessions/{id}/preview.mp4` | hình có overlay (H.264, fragmented MP4, ≤ 2,5 Mbps ở 720p – nên dùng) |
| `GET` | `/api/challenges` | thư viện: mọi Challenge đã lưu (mới nhất trước), kèm đường dẫn `image`, `video` – còn nguyên sau khi phiên kết thúc và sau khi khởi động lại dịch vụ |
| `GET` | `/api/challenges/{session}/{run}/{file}` | file minh chứng: `challenge_NN.jpg`, `challenge_NN.mp4` |
| `DELETE` | `/api/challenges/{session}/{run}/{số}` | xoá một Challenge đã lưu (`số` = `id + 1`) |
| `POST` | `/api/court` | dò sân tự động hoặc kiểm tra 4 góc cho một nguồn; `"snap": true` kéo 4 góc đặt gần đúng vào vạch sơn |
| `GET` | `/api/frame?source=…` | ảnh tĩnh của nguồn (để hiệu chỉnh sân) |
| `POST` | `/api/uploads` | tải file video lên (multipart, trường `file`) → `source` |
| `GET` | `/api/samples`, `/api/health` | danh sách video mẫu, tình trạng dịch vụ |

### Tạo phiên
```bash
curl -X POST http://HOST:8000/api/sessions -H 'Content-Type: application/json' -d '{
  "source": "rtsp://camera/stream",
  "players": 2,
  "names": ["An", "Bình"],
  "court": [[622,553],[1296,554],[1411,1015],[507,1015]]
}'
```
| Trường | Mặc định | Ý nghĩa |
|---|---|---|
| `source` | – | URL luồng (`rtsp://`, `rtmp://`, `http(s)://`, `udp://`, `srt://`), `sample:<tên file>` hoặc `upload:<id>` |
| `players`, `names` | 2, `P1…` | như trên |
| `court` | tự dò | 4 góc `[x, y]`. Bỏ trống: luồng live dùng 3 giây đầu để dò (các khung hình đó không được phân tích) |
| `latency_s`, `detect_fps`, `player_stride` | 1.3, tự động | như `LiveAnalyzer` |
| `realtime`, `loop` | true, false | chỉ cho nguồn là file: phát đúng tốc độ thật / lặp lại khi hết |
| `preview_width` | 1280 | bề rộng hình preview (320–1920); nhỏ hơn thì nhẹ CPU và đường truyền hơn |
| `preview_kbps` | 2500 | trần bitrate của preview H.264 |
| `keep_alive` | false | **mới:** để phiên chạy tiếp khi không có ai kết nối. Mặc định, phiên không có WebSocket, không có người xem preview và không ai gọi `GET /api/sessions/{id}` trong 90 s sẽ tự dừng (tab bị đóng thì nhường chỗ). Backend chạy "bắn rồi quên" phải đặt `true` |

Trả về `{"id", "status", "ws", "preview", "video", "video_codec", "queue_position", …}`. Mặc định tối đa 2 phiên chạy cùng lúc (`--max-sessions`). **Mới:** phiên thứ 3 trở đi không bị từ chối mà **xếp hàng** (`status: "queued"`, `queue_position` = 1, 2, …) và tự chạy khi có chỗ. Chỉ khi đã có 8 phiên chờ thì mới trả HTTP 429. `/api/health` có thêm `queued` và `max_queue`.

Nguồn là URL: nếu luồng bị ngắt, máy chủ tự mở lại trong tối đa 60 s (`status: "reconnecting"`, `reconnects` đếm số lần). Nguồn URL là video ghi sẵn (http, HLS phát lại) thì kết thúc khi hết. Dịch vụ nhận ra loại nguồn trong 4 s đầu và trả `source_kind`: `file` / `recording` / `live`.

`/api/court` trả thêm `auto` (sân do máy dò), `trusted` (máy dò có chắc không; `false` thì nên để người dùng kiểm tra) và `method` (`broadcast` / `any-view` / `manual`). Phiên trả `court_trusted` và `court_method` trong `hello`. Góc sân được phép nằm ngoài khung hình. Không tìm thấy sân thì `found: false`; tạo phiên mà không gửi `court` sẽ kết thúc với lỗi "court not found".
Đường dẫn file trên máy chủ chỉ được nhận khi chạy với `--allow-local-paths`.

### Bản tin WebSocket
Mọi bản tin là JSON có trường `type`:

| `type` | Khi nào | Nội dung |
|---|---|---|
| `hello` | khi kết nối, và mỗi lần phân tích (bắt đầu/lặp lại) | thông tin phiên: `fps`, `frame_size`, `names`, `court_corners`, `court_fit`, `device`, `player_stride`, `detect_fps`, `latency_frames`, `latency_s` |
| `status` | đổi trạng thái | `status`: (`queued` + `queue_position`) → `calibrating` → `running` (↔ `reconnecting`) → `finished` / `stopped` / `error` (+ `error`) |
| `update` | mỗi khung hình | xem dưới |
| `highlight` | replay của cú đánh hay nhất loạt đánh đã dựng xong (vài giây sau khi loạt đánh kết thúc) | cú đánh đó + `number`, `image`, `video`, `session`, `run`, `source`, `saved_at` |
| `challenge` | minh chứng của một lần cầu chạm sân đã dựng xong và đã lưu (vài giây sau sự kiện `landing`) | các trường của `landing` + `image`, `video` (URL tương đối), `session`, `run`, `source`, `saved_at` |
| `end` | hết nguồn | `summary`: tổng kết (người chơi, toàn bộ cú đánh, `challenges`, `awards`) |

Bản tin `update` (chính là `LiveUpdate.to_dict()` + `perf`):
```json
{
  "type": "update",
  "frame_index": 293,
  "time_s": 9.747,
  "timestamp": 1796015566.33,
  "players": [
    {"slot": 0, "name": "An",   "valid": true, "court_xy": [2.46, 11.08], "box": [798.3, 669.5, 954.3, 913.3], "distance_m": 14.44},
    {"slot": 1, "name": "Bình", "valid": true, "court_xy": [3.88, 4.91],  "box": [1007.2, 497.5, 1115.3, 693.2], "distance_m": 28.90}
  ],
  "shuttle_xy": [1156.9, 543.8],
  "events": [
    {"type": "hit_update", "id": 9, "frame": 262, "time_s": 8.72, "slot": 0, "player": "An", "rally": 0, "inferred": false,
     "court_xy": [2.1, 10.9], "shuttle_xy": [840.2, 700.1], "height_m": 1.62,
     "speed_kmh": 131.36, "avg_kmh": 35.49, "dist_m": 10.17, "flight_s": 1.03},
    {"type": "hit", "id": 10, "frame": 293, "time_s": 9.75, "slot": 1, "player": "Bình", "rally": 0, "inferred": false,
     "court_xy": [3.88, 4.91], "shuttle_xy": [1156.9, 543.8], "height_m": 1.34}
  ],
  "n_hits": 11,
  "last_speed_kmh": 131.36,
  "max_speed_kmh": 297.43,
  "rally": 0,
  "perf": {"frames_in": 332, "analysis_ms": 20.0, "max_fps": 49.9, "input_fps": 30.0, "delay_s": 1.31}
}
```
| Trường | Ý nghĩa |
|---|---|
| `frame_index`, `time_s` | số thứ tự khung hình tính từ đầu phiên và thời gian tương ứng (`frame_index / fps`) |
| `timestamp` | thời điểm khung hình đó đi vào bộ phân tích (epoch giây; với thư viện Python là giá trị bạn truyền vào `push`) |
| `players[].valid` | `false` khi người chơi không được nhìn thấy quá 1 s → `court_xy`, `box` là `null` |
| `players[].court_xy` | vị trí chân trên sân (mét), đã làm mượt |
| `players[].box` | khung bao `[x1, y1, x2, y2]` trên ảnh gốc |
| `players[].distance_m` | quãng đường cộng dồn từ đầu phiên |
| `shuttle_xy` | vị trí cầu trên ảnh gốc, `null` khi không thấy |
| `events` | sự kiện được báo kèm khung hình này (thường rỗng) |
| `n_hits`, `last_speed_kmh`, `max_speed_kmh`, `rally` | số liệu cộng dồn tính tới các sự kiện đã báo; `rally` đếm từ 0 |
| `perf` | chỉ có ở dịch vụ: thời gian xử lý trung bình, tốc độ tối đa, tốc độ nguồn, độ trễ thực tế |

Sự kiện cầu chạm sân (Challenge) – `type: "landing"` trong `events`:
```json
{"type": "landing", "id": 0, "frame": 519, "time_s": 17.27, "hit_id": 18, "slot": 1, "player": "Bình", "rally": 0,
 "court_xy": [5.488, 12.901], "shuttle_xy": [1316.2, 991.9],
 "call": "in", "margin_m": 0.172, "line": "sideline", "uncertainty_m": 0.084, "confident": true, "estimated": false}
```
| Trường | Ý nghĩa |
|---|---|
| `frame`, `time_s` | khung hình cầu chạm sân (bản tin tới sau đó tới 2 s vì phải thấy cầu nằm lại trên sân; sớm hơn nếu gặp cắt cảnh/hết luồng) |
| `kind`, `rest_end` | `"rest"` = thấy cầu dừng và nằm lại (tới khung hình `rest_end`); `"skid"` = cầu chạm sân rồi trượt tiếp, điểm rơi là lần chạm đầu tiên, nội suy giữa hai khung hình (`contact_px` = sai số nội suy); `"bounce"` = thấy cầu nảy trên sân rồi không nằm yên (điểm nảy là điểm rơi); `"lost"` = không thấy cầu chạm sân, lấy điểm cuối cùng nhìn thấy (chỉ loại này có `estimated: true`) |
| `spread_px` | độ lệch (px, vuông góc với vạch) giữa các phép đo lại trên khung hình chạm sân và hai khung hình kế tiếp; nửa giá trị này được cộng vào sai số |
| `hit_id`, `slot`, `player` | cú đánh cuối cùng trước khi cầu rơi và người đánh |
| `court_xy` | điểm rơi trên sân (mét) |
| `call` | `"in"` / `"out"` so với nửa sân đối phương của người đánh (đơn/đôi theo `players`) |
| `margin_m` | khoảng cách tới vạch gần nhất: dương = trong sân, âm = ngoài |
| `line` | vạch quyết định: `sideline` (biên dọc), `baseline` (cuối sân), `net` (điểm rơi gần lưới nhất: `call: "in"` = vừa qua lưới, rơi trong sân đối phương; `call: "out"` = **không qua lưới**, rơi bên sân người đánh) |
| `uncertainty_m`, `confident` | sai số ước lượng theo hướng vuông góc với `line`; `confident: false` khi `|margin_m|` nhỏ hơn sai số (sát vạch) |
| `method`, `margin_px`, `uncertainty_px`, `on_line`, `line_width_px` | `method: "line"` khi khoảng cách được đo trực tiếp trên ảnh tới vạch sơn thật (chính xác nhất; `margin_px`/`uncertainty_px` là phép đo đó tính bằng pixel ảnh gốc, `margin_m` tính tới mép ngoài của vạch); `"model"` khi không thấy rõ vạch cạnh điểm rơi và phải dùng mô hình sân. `on_line: true` = ảnh quả cầu chạm ảnh của vạch, sai số được nới rộng |
| `refined`, `coarse_shuttle_xy` | `refined: true` khi điểm rơi đã được đo lại trên khung hình gốc (mép dưới quả cầu, dưới 1 px); khi đó `shuttle_xy`, `court_xy`, `margin_m`, `call`, `uncertainty_m` là giá trị đã đo lại và `coarse_shuttle_xy` giữ điểm thô của TrackNet |
| `estimated` | `true` khi mất dấu cầu trước lúc chạm sân, điểm rơi là điểm cuối cùng nhìn thấy |
| `on_player` | `true` khi điểm rơi trùng vị trí một người chơi trên hình (có thể là bắt cầu) → `confident` luôn `false` |

Sự kiện `landing` trong `events` luôn là giá trị **thô** (`refined: false`, chỉ từ quỹ đạo TrackNet). Giá trị **đã đo
lại** nằm trong bản tin `challenge` / kết quả của `ChallengeRecorder` (vài giây sau) và trong `challenges` của file
thống kê offline – nên lấy kết luận cuối cùng từ đó; hiếm khi một pha sát vạch có thể đổi `call` sau khi đo lại.

Sau một `landing` hoặc một điểm cắt cảnh, cú đánh kế tiếp bắt đầu loạt đánh mới (`rally` tăng 1). Các điểm cắt cảnh
đã nhận biết có trong `cuts` của bản tổng kết/file thống kê.

Mỗi cú đánh có nhiều nhất một `landing`. Đây là ước lượng từ một camera – xem giới hạn trong README.

Loại cú đánh và replay:
- Mỗi cú đánh có thêm `shot` (`serve`/`smash`/`clear`/`drop`/`drive`/`net`/`lift`) và `target_xy` (nơi cầu bay tới,
  mét trên sân) ngay khi biết cú đánh kế tiếp hoặc điểm rơi – cùng lúc với tốc độ, nên cũng có thể tới dạng tạm tính.
  Đây là quy tắc kinh nghiệm, chưa được kiểm chứng với nhãn của người. Khi đường bay không đo được thời gian
  (`speed_unmeasured`, xem dưới) chỉ còn `serve`/`net`/`lift` (nhận ra từ vị trí); các loại khác thì không có `shot`.
- Bản tin `highlight` (chỉ ở dịch vụ): replay của cú hay nhất loạt đánh đã dựng xong. Gồm các trường của cú đánh đó
  + `number`, `image`, `video` (URL tương đối), `session`, `run`, `source`, `saved_at`. Danh sách đã lưu:
  `GET /api/highlights`; xoá: `DELETE /api/highlights/{session}/{run}/{number}`.
- Với thư viện Python, dùng `HighlightRecorder` y như `ChallengeRecorder`:
  ```python
  from badminton_analytics import HighlightRecorder
  hl = HighlightRecorder(live, "highlights/", on_ready=lambda h: publish_highlight(h))   # h có "video", "image"
  ...
  if update: hl.feed(update.tag, update)
  ...
  hl.close()
  ```
  Nó chọn cú hay nhất trên toàn bộ pha cầu nhưng chỉ giữ khoảng 10 giây khung hình (6 giây gần nhất và đoạn quanh hai
  cú hay nhất tính đến lúc đó; ~8 MB mỗi giây với 1080p), nên bộ nhớ không tăng theo độ dài pha cầu.

Danh hiệu cuối trận (`awards`): có trong file thống kê offline (`stats["awards"]`), `live.summary()` và
bản tin `end` của dịch vụ. Ví dụ:
```json
"awards": {
  "mvp": {"slot": 2, "name": "Trần Quốc Huy", "wins": 0, "shots": 10, "fastest_kmh": 146.2, "distance_m": 62.5},
  "most_distance": {"slot": 2, "name": "Trần Quốc Huy", "value": 62.5, "unit": "m", "label": "CHẠY NHIỀU NHẤT", "text": "63 m"},
  "hardest_hit": {"slot": 2, "name": "Trần Quốc Huy", "value": 146.2, "unit": "km/h", "label": "CÚ ĐÁNH MẠNH NHẤT", "text": "146 km/h"},
  "best_touch": {"slot": 0, "name": "Nguyễn Hữu Chính", "value": 5, "shots": 13, "unit": "net/drop shots", "label": "KHÉO TAY NHẤT", "text": "5/13 cú bỏ nhỏ"}
}
```
- `mvp`: nhiều điểm thắng nhất (`wins`, tính từ kết luận cầu trong/ngoài; ở đánh đôi, điểm do bên kia đánh hỏng
  được tính cho cả hai người, cú ăn điểm trực tiếp tính riêng cho người đánh). Không có kết luận nào, hoặc hoà, thì
  xét người đóng góp nhiều nhất: tỉ lệ cú đánh, cú nhanh nhất, quãng đường – mỗi thứ so với người cao nhất trận.
- Chỉ tính cái thật sự thấy: cú đánh suy ra không tính, tốc độ tạm tính không tính.
- `hardest_hit` không có khi trận không đo được tốc độ nào; `best_touch` chỉ có khi người đó đánh từ 4 cú trở lên
  và có ít nhất một cú bỏ nhỏ/lưới.

Sự kiện cú đánh:
- `hit` – cú đánh mới. Được báo đúng ở bản tin của khung hình xảy ra cú đánh (`frame == frame_index`); riêng cú đánh
  **suy ra** (`inferred: true`, do luật luân phiên: hai cú liên tiếp cùng một bên nghĩa là đã sót một cú của bên kia)
  được báo muộn hơn, kèm `frame`/`time_s` thật của nó.
- `hit_update` – cùng `id` với một `hit` đã báo, có thêm số liệu: `speed_kmh` (tốc độ ban đầu ước lượng),
  `avg_kmh`, `dist_m`, `flight_s`. Tốc độ cần cú đánh **kế tiếp**. Để không hiện chậm một nhịp, các trường này được
  gửi sớm với `speed_provisional: true` (tính từ cú kế tiếp khi nó mới được nhìn thấy, chưa xác nhận) – thường nằm
  ngay trong sự kiện `hit` – rồi một `hit_update` không có cờ đó mang giá trị chính thức (thường trùng hoặc lệch vài
  km/h). `last_speed_kmh` dùng cả giá trị tạm tính; `max_speed_kmh` chỉ tính giá trị chính thức.
- `speed_unmeasured: true` – đã biết cú kế tiếp nhưng **không đo được tốc độ** và sẽ không có tốc độ cho cú này: cú
  kế tiếp là cú suy ra và đường bay ngắn hơn 0,3 s, hoặc bộ bám cầu nhảy sang một quả cầu khác giữa đường bay (cầu
  nằm trên sàn, cầu trong tay người, cầu của sân bên cạnh – hay gặp ở sân tập đông người). Nếu trước đó đã gửi tốc
  độ tạm tính cho cú này thì `hit_update` mang cờ này thay thế nó: bỏ tốc độ đã hiện. Trước đây những đường bay
  như vậy cho ra tốc độ 330–400 km/h ở video nghiệp dư.
  Hiếm khi `hit_update` cũng dời `frame`/`slot` của cú đánh gần nhất (tìm thấy ứng viên tốt hơn cho cùng một cú).
- `hit_removed` – rút lại một `hit` đã báo (`id`): cầu chỉ bay lướt qua người chơi rồi chạm sân bên phía họ trong
  vòng 0,5 s, hoặc "cú đánh" phát sinh khi cầu đã nằm trên sân – không phải cú đánh. Cú đánh liền trước có thể nhận
  thêm một `hit_update` không còn các trường tốc độ (tốc độ của nó đã được tính tới một cú đánh không có thật). `n_hits` giảm 1; sự kiện `landing` đi ngay sau đó được tính cho người đánh trước.
- Cú đánh cuối của một loạt đánh không có tốc độ. Cách dùng đơn giản: giữ một bảng theo `id`, ghi đè khi có bản tin mới.

Ví dụ nhận bản tin:
```python
import asyncio, json, websockets

async def main():
    async with websockets.connect("ws://HOST:8000/api/sessions/ID/ws") as ws:
        async for raw in ws:
            m = json.loads(raw)
            if m["type"] == "update":
                for ev in m["events"]:
                    print(ev["type"], ev["player"], ev.get("speed_kmh"))
asyncio.run(main())
```
```js
const ws = new WebSocket("ws://HOST:8000/api/sessions/ID/ws");
ws.onmessage = e => { const m = JSON.parse(e.data); if (m.type === "update") render(m); };
```
Client chậm sẽ bị bỏ bớt bản tin **cũ nhất** (hàng đợi 600 bản tin ≈ 20 s), không làm chậm việc phân tích.

---

## 4. File thống kê offline (`*_stats.json`, `schema_version: 4`)
`analyze_video` trả về và ghi ra:
```json
{
  "schema_version": 4, "video": "tran_dau.mp4", "fps": 30.06, "frames": 494, "frame_size": [1920, 1080],
  "court_fit": 1.0, "court_corners": [[622.4, 552.7], [1296.3, 553.7], [1411.3, 1014.8], [507.0, 1014.7]],
  "players": [{"name": "An", "distance_m": 28.4, "tracked_pct": 100.0}, …],
  "hits": [ …cùng các trường như sự kiện cú đánh ở trên… ],
  "challenges": [ …các trường của sự kiện landing + "image", "video" (đường dẫn file minh chứng)… ],
  "highlights": [ …cú đánh được chọn + "number", "image", "video" (clip replay)… ],
  "shuttle": {"visible_pct": 97.6, "xy": [[x, y] hoặc null cho từng khung hình]}
}
```
So với bản script cũ: mỗi cú đánh có thêm `id`, `slot`, `court_xy`, `shuttle_xy`, `height_m`; thêm `schema_version`,
`frame_size`, `challenges`. Các trường cũ giữ nguyên tên và giá trị.

---

## 5. Kiểm tra sau khi cài
```bash
pip install "badminton_analytics-0.9.1-py3-none-any.whl[server,video]"
badminton-analytics weights                      # hoặc đặt BADMINTON_WEIGHTS=/duong/dan/weights
badminton-analytics live video_cua_ban.mp4 --jsonl thu.jsonl --max-frames 600
```
Dòng log cuối cho biết tốc độ xử lý (`… fps on cuda`): phải **lớn hơn fps của nguồn** thì mới chạy live được.
Máy có GPU NVIDIA cần `onnxruntime-gpu` thay cho `onnxruntime` (xem mục Cài đặt trong [README](../README.md)); nếu thấy cảnh báo
`a GPU was asked for, but this ONNX Runtime cannot use it` thì bộ phát hiện người đang chạy bằng CPU.

Giới hạn và giấy phép (YOLO11 là AGPL-3.0): xem [README](../README.md).


## Nhiều góc máy (từ 0.9.0)
`live.summary()["courts"]` và `stats["courts"]` liệt kê sân của từng vị trí máy quay: `[{frame, corners, fit}]`.
`court_corners` vẫn là sân của cảnh đầu. Trong code, `court.at(frame)` trả về sân đúng cho một khung hình.
Với camera cố định danh sách luôn chỉ có một mục.

## Nhãn tốc độ bám theo quả cầu (từ 0.9.1)
Khi máy quay bị xê dịch, sân được dò lại và bản tin `update` có thêm `court_corners` mới (`null`: máy quay không còn
hướng vào sân). App tự vẽ khung sân thì cập nhật theo trường này.

Chỉ là thay đổi về hình: `Overlay.draw` (video offline, hình xem trước `preview.mjpg` và `LiveAnalyzer` khi bật vẽ) tự vẽ
một nhãn tốc độ đi theo quả cầu sau mỗi cú đánh có `speed_kmh`. **Không có trường mới** trong bản tin WebSocket hay file
thống kê. Nếu bên tích hợp tự vẽ giao diện từ bản tin `update` thì dùng `shuttle_xy` (toạ độ cầu) và `speed_kmh` của sự
kiện `hit` / `hit_update` để vẽ nhãn tương tự; ngưỡng màu lấy từ `badminton_analytics.render.speed_colour(kmh)`.
