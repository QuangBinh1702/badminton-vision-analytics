"""Review and refine 17-keypoint COCO pose drafts on Windows with a zoomed person inspector."""
from __future__ import annotations

import argparse
import copy
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from PIL import Image, ImageTk
import numpy as np

from .dataset import DEFAULT_ROOT, SPLITS, read
from .pose_dataset import (
    KPT_NAMES, SKELETON, _estimate_pose_for_box, pose_frames, pose_image_path, pose_review_path, save_pose_review,
)

PART_COLORS = (
    "#00e5ff", "#00e5ff", "#00e5ff", "#00e5ff", "#00e5ff",  # 0-4 head
    "#76ff03", "#64dd17", "#76ff03", "#64dd17", "#b2ff59", "#aeea00",  # 5-10 shoulders & arms
    "#ffeb3b", "#fdd835", "#ff9800", "#fb8c00", "#ff5252", "#ff1744",  # 11-16 hips, knees, ankles
)


class PoseReviewer:
    def __init__(self, window, items):
        self.window, self.items, self.index = window, items, 0
        window.title("Cầu lông • Duyệt khớp xương (YOLO-Pose)")
        window.geometry(f"{int(window.winfo_screenwidth() * 0.92)}x{int(window.winfo_screenheight() * 0.88)}")

        self.title = tk.Label(window, anchor="w", padx=10, pady=6, font=("Segoe UI", 10, "bold"))
        self.title.pack(fill="x")

        bar = tk.Frame(window)
        bar.pack(side="bottom", fill="x")
        actions = [
            ("Enter · Lưu & tiếp", self.approve),
            ("Tab · Người tiếp", self.next_person),
            ("Del · Xóa người", self.delete_active_person),
            ("S · Loại ảnh", self.skip),
            ("Z · Hoàn tác", self.undo),
            ("R · Nhãn máy", self.reset),
            ("← Trước", lambda: self.move(-1)),
            ("Sau →", lambda: self.move(1)),
        ]
        for text, command in actions:
            tk.Button(bar, text=text, command=command).pack(side="left", padx=3, pady=4)
        tk.Label(
            window,
            text="Ảnh trái: Nhấp chọn người  •  Kéo chuột trái thêm người thiếu  •  Chuột phải xóa người   |   "
                 "Ảnh phải: Kéo điểm sửa  •  Chuột phải đổi Rõ→Che→Xóa",
        ).pack(side="bottom")

        body = tk.Frame(window)
        body.pack(expand=True, fill="both")

        self.canvas = tk.Canvas(body, bg="#14202a", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", expand=True, fill="both")

        side = tk.Frame(body, width=380, bg="#1c2a35")
        side.pack(side="right", fill="y")
        side.pack_propagate(False)

        self.zoom_title = tk.Label(side, text="Phóng to người đang chọn", fg="#e0f2f1", bg="#1c2a35", pady=4)
        self.zoom_title.pack(fill="x")
        self.zoom_canvas = tk.Canvas(side, width=370, height=430, bg="#0f1820", highlightthickness=0, cursor="crosshair")
        self.zoom_canvas.pack(padx=5, pady=2)

        pal_frame = tk.Frame(side, bg="#1c2a35")
        pal_frame.pack(fill="both", expand=True, padx=6, pady=4)
        self.kpt_buttons = []
        for idx, name in enumerate(KPT_NAMES):
            btn = tk.Button(
                pal_frame, text=f"{idx:02d} {name}", anchor="w", width=13,
                command=lambda k=idx: self.arm_keypoint(k),
            )
            btn.grid(row=idx // 2, column=idx % 2, padx=2, pady=1, sticky="ew")
            self.kpt_buttons.append(btn)
        pal_frame.columnconfigure(0, weight=1)
        pal_frame.columnconfigure(1, weight=1)

        for key, fn in (("Return", self.approve), ("s", self.skip), ("z", self.undo), ("r", self.reset),
                        ("Left", lambda: self.move(-1)), ("Right", lambda: self.move(1)),
                        ("Tab", self.next_person), ("space", self.next_person),
                        ("Delete", self.delete_active_person)):
            window.bind(f"<{key}>", lambda _e, f=fn: f() or "break")
        window.protocol("WM_DELETE_WINDOW", self.close)

        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<Button-1>", self.on_main_down)
        self.canvas.bind("<B1-Motion>", self.on_main_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_main_up)
        self.canvas.bind("<Button-3>", self.on_main_right)
        self.zoom_canvas.bind("<Button-1>", self.on_zoom_down)
        self.zoom_canvas.bind("<B1-Motion>", self.on_zoom_drag)
        self.zoom_canvas.bind("<ButtonRelease-1>", self.on_zoom_up)
        self.zoom_canvas.bind("<Button-3>", self.on_zoom_right)

        self.active_person = 0
        self.armed_kpt = None
        self.dragging_kpt = None
        self.main_origin = None
        self._pose_detector = None
        self.zoom_roi = (0.0, 0.0, 1.0, 1.0)
        self.load()

    def load(self):
        self.meta, self.draft = self.items[self.index]
        info = read(self.draft)
        self.flags = ", ".join(info.get("flags", [])) or "normal"
        self.seconds = info.get("seconds", 0.0)
        self.image = Image.open(pose_image_path(self.draft)).convert("RGB")
        self.auto = copy.deepcopy(info["items"])
        rev_path = pose_review_path(self.draft)
        saved = read(rev_path) if rev_path.exists() else {"items": self.auto, "status": "pending"}
        self.saved = copy.deepcopy(saved["items"])
        self.state = saved["status"]
        self.person_items = copy.deepcopy(self.saved)
        self.history = []
        self.active_person = 0
        self.armed_kpt = None
        self.dragging_kpt = None
        self.main_origin = None
        self.resize()

    def resize(self, _event=None):
        w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        scale = min(w / self.image.width, h / self.image.height)
        self.w, self.h = max(1, int(self.image.width * scale)), max(1, int(self.image.height * scale))
        self.left, self.top = (w - self.w) // 2, (h - self.h) // 2
        self.photo = ImageTk.PhotoImage(self.image.resize((self.w, self.h)))
        self.canvas.delete("all")
        self.canvas.create_image(self.left, self.top, image=self.photo, anchor="nw")
        self.draw()

    def draw(self):
        self.canvas.delete("ov")
        if self.person_items and self.active_person >= len(self.person_items):
            self.active_person = 0
        for p_idx, item in enumerate(self.person_items):
            l, t, r, b = item["box"]
            active = p_idx == self.active_person
            color = "#00e5ff" if active else "#38ff8c"
            self.canvas.create_rectangle(
                self.left + l * self.w, self.top + t * self.h,
                self.left + r * self.w, self.top + b * self.h,
                tags="ov", outline=color, width=3 if active else 2,
            )
            kpts = item["keypoints"]
            for a, c in SKELETON:
                if kpts[a][2] > 0 and kpts[c][2] > 0:
                    self.canvas.create_line(
                        self.left + kpts[a][0] * self.w, self.top + kpts[a][1] * self.h,
                        self.left + kpts[c][0] * self.w, self.top + kpts[c][1] * self.h,
                        tags="ov", fill=color, width=2 if active else 1,
                    )
            for k_idx, (kx, ky, kv) in enumerate(kpts):
                if kv <= 0:
                    continue
                px, py = self.left + kx * self.w, self.top + ky * self.h
                rad = 3 if active else 2
                self.canvas.create_oval(px - rad, py - rad, px + rad, py + rad, tags="ov",
                                        fill=PART_COLORS[k_idx] if kv == 2 else "#14202a",
                                        outline=PART_COLORS[k_idx], width=2 if kv == 1 else 1)

        dirty = " *" if self.person_items != self.saved else ""
        self.title.config(
            text=f"{self.index + 1}/{len(self.items)}   {self.meta['split']}   {self.meta['name']}   "
                 f"{self.seconds:.1f}s   {self.flags}   {len(self.person_items)} người   {self.state}{dirty}"
        )
        self.draw_zoom()

    def draw_zoom(self):
        self.zoom_canvas.delete("all")
        if not self.person_items:
            self.zoom_title.config(text="Không có người trong ảnh")
            return
        item = self.person_items[self.active_person]
        x1, y1, x2, y2 = item["box"]
        bw, bh = x2 - x1, y2 - y1
        zx0 = max(0.0, x1 - 0.30 * bw)
        zy0 = max(0.0, y1 - 0.20 * bh)
        zx1 = min(1.0, x2 + 0.30 * bw)
        zy1 = min(1.0, y2 + 0.25 * bh)
        self.zoom_roi = (zx0, zy0, zx1, zy1)

        crop = self.image.crop((
            int(zx0 * self.image.width), int(zy0 * self.image.height),
            max(int(zx0 * self.image.width) + 2, int(zx1 * self.image.width)),
            max(int(zy0 * self.image.height) + 2, int(zy1 * self.image.height)),
        ))
        cw, ch = 370, 430
        scale = min(cw / crop.width, ch / crop.height)
        self.zw, self.zh = max(1, int(crop.width * scale)), max(1, int(crop.height * scale))
        self.zleft, self.ztop = (cw - self.zw) // 2, (ch - self.zh) // 2
        self.zoom_photo = ImageTk.PhotoImage(crop.resize((self.zw, self.zh)))
        self.zoom_canvas.create_image(self.zleft, self.ztop, image=self.zoom_photo, anchor="nw")

        def to_z(nx, ny):
            rx = (nx - zx0) / max(zx1 - zx0, 1e-6)
            ry = (ny - zy0) / max(zy1 - zy0, 1e-6)
            return self.zleft + rx * self.zw, self.ztop + ry * self.zh

        bx0, by0 = to_z(x1, y1)
        bx1, by1 = to_z(x2, y2)
        self.zoom_canvas.create_rectangle(bx0, by0, bx1, by1, outline="#00e5ff", dash=(4, 3), width=1)
        kpts = item["keypoints"]
        for a, c in SKELETON:
            if kpts[a][2] > 0 and kpts[c][2] > 0:
                ax, ay = to_z(kpts[a][0], kpts[a][1])
                cx, cy = to_z(kpts[c][0], kpts[c][1])
                self.zoom_canvas.create_line(ax, ay, cx, cy, fill="#80d8ff", width=2)
        for k_idx, (kx, ky, kv) in enumerate(kpts):
            btn = self.kpt_buttons[k_idx]
            if k_idx == self.armed_kpt:
                btn.config(bg="#0288d1", fg="white")
            elif kv == 2:
                btn.config(bg="#263238", fg="#a5d6a7")
            elif kv == 1:
                btn.config(bg="#3e2723", fg="#ffe082")
            else:
                btn.config(bg="#37474f", fg="#ef9a9a")
            if kv <= 0:
                continue
            px, py = to_z(kx, ky)
            rad = 6 if k_idx == self.armed_kpt else 5
            self.zoom_canvas.create_oval(
                px - rad, py - rad, px + rad, py + rad,
                fill=PART_COLORS[k_idx] if kv == 2 else "#0f1820",
                outline=PART_COLORS[k_idx], width=2,
            )
            self.zoom_canvas.create_text(px + 9, py - 8, text=str(k_idx), fill="white", font=("Segoe UI", 8, "bold"))

        vis_n = sum(1 for _, _, v in kpts if v > 0)
        self.zoom_title.config(text=f"Người {self.active_person + 1}/{len(self.person_items)} • {vis_n}/17 khớp")

    def arm_keypoint(self, k_idx):
        self.armed_kpt = None if self.armed_kpt == k_idx else k_idx
        self.draw_zoom()

    def next_person(self):
        if self.person_items:
            self.active_person = (self.active_person + 1) % len(self.person_items)
            self.armed_kpt = None
            self.draw()

    def _main_to_norm(self, event):
        nx = float(min(1.0, max(0.0, (event.x - self.left) / max(self.w, 1))))
        ny = float(min(1.0, max(0.0, (event.y - self.top) / max(self.h, 1))))
        return nx, ny

    def _hit_person(self, nx, ny):
        return min(
            (i for i, it in enumerate(self.person_items)
             if it["box"][0] <= nx <= it["box"][2] and it["box"][1] <= ny <= it["box"][3]),
            key=lambda i: (self.person_items[i]["box"][2] - self.person_items[i]["box"][0])
                          * (self.person_items[i]["box"][3] - self.person_items[i]["box"][1]),
            default=None,
        )

    def _auto_pose_in_box(self, norm_box):
        weights = Path("weights/yolo11n-pose.pt")
        if not weights.is_file():
            return [[0.0, 0.0, 0] for _ in range(17)], 0.0
        if self._pose_detector is None:
            from badminton_analytics.models import YoloDetector
            self._pose_detector = YoloDetector(str(weights), device="cpu", imgsz=384, conf=0.15)
        frame_bgr = np.ascontiguousarray(np.asarray(self.image)[:, :, ::-1])
        return _estimate_pose_for_box(self._pose_detector, frame_bgr, norm_box)

    def on_main_down(self, event):
        self.main_origin = self._main_to_norm(event)

    def on_main_drag(self, event):
        if self.main_origin is None:
            return
        self.draw()
        u, v = self.main_origin
        x, y = self._main_to_norm(event)
        self.canvas.create_rectangle(
            self.left + min(u, x) * self.w, self.top + min(v, y) * self.h,
            self.left + max(u, x) * self.w, self.top + max(v, y) * self.h,
            tags="ov", outline="white", dash=(4, 3), width=2,
        )

    def on_main_up(self, event):
        if self.main_origin is None:
            return
        u, v = self.main_origin
        x, y = self._main_to_norm(event)
        self.main_origin = None
        if abs(x - u) * max(self.w, 1) >= 6 and abs(y - v) * max(self.h, 1) >= 6:
            box = [min(u, x), min(v, y), max(u, x), max(v, y)]
            self._push_history()
            kpts, conf = self._auto_pose_in_box(box)
            self.person_items.append({"box": box, "keypoints": kpts, "pose_conf": round(conf, 3)})
            self.active_person = len(self.person_items) - 1
            self.armed_kpt = None
            self.draw()
            return
        best = self._hit_person(x, y)
        if best is not None:
            self.active_person = best
            self.armed_kpt = None
        self.draw()

    def on_main_right(self, event):
        nx, ny = self._main_to_norm(event)
        hit_p = self._hit_person(nx, ny)
        if hit_p is None:
            return
        self._push_history()
        del self.person_items[hit_p]
        if self.active_person >= len(self.person_items):
            self.active_person = max(0, len(self.person_items) - 1)
        self.armed_kpt = None
        self.draw()

    def delete_active_person(self):
        if not self.person_items:
            return
        self._push_history()
        del self.person_items[self.active_person]
        if self.active_person >= len(self.person_items):
            self.active_person = max(0, len(self.person_items) - 1)
        self.armed_kpt = None
        self.draw()

    def _zoom_to_norm(self, event):
        zx0, zy0, zx1, zy1 = self.zoom_roi
        rx = (event.x - self.zleft) / max(self.zw, 1)
        ry = (event.y - self.ztop) / max(self.zh, 1)
        nx = float(min(1.0, max(0.0, zx0 + rx * (zx1 - zx0))))
        ny = float(min(1.0, max(0.0, zy0 + ry * (zy1 - zy0))))
        return nx, ny

    def _nearest_kpt(self, event, max_px=14):
        if not self.person_items:
            return None
        zx0, zy0, zx1, zy1 = self.zoom_roi
        kpts = self.person_items[self.active_person]["keypoints"]
        best, best_d = None, max_px ** 2
        for i, (kx, ky, kv) in enumerate(kpts):
            if kv <= 0:
                continue
            px = self.zleft + ((kx - zx0) / max(zx1 - zx0, 1e-6)) * self.zw
            py = self.ztop + ((ky - zy0) / max(zy1 - zy0, 1e-6)) * self.zh
            d2 = (px - event.x) ** 2 + (py - event.y) ** 2
            if d2 < best_d:
                best, best_d = i, d2
        return best

    def _push_history(self):
        self.history.append(copy.deepcopy(self.person_items))

    def on_zoom_down(self, event):
        if not self.person_items:
            return
        if self.armed_kpt is not None:
            self._push_history()
            nx, ny = self._zoom_to_norm(event)
            vis = 1 if (event.state & 0x0001) else 2
            self.person_items[self.active_person]["keypoints"][self.armed_kpt] = [nx, ny, vis]
            self.dragging_kpt = self.armed_kpt
            self.armed_kpt = None
            self.draw()
            return
        hit_k = self._nearest_kpt(event)
        if hit_k is not None:
            self._push_history()
            self.dragging_kpt = hit_k

    def on_zoom_drag(self, event):
        if self.dragging_kpt is None or not self.person_items:
            return
        nx, ny = self._zoom_to_norm(event)
        kv = self.person_items[self.active_person]["keypoints"][self.dragging_kpt][2]
        self.person_items[self.active_person]["keypoints"][self.dragging_kpt] = [nx, ny, max(1, kv)]
        self.draw_zoom()

    def on_zoom_up(self, _event):
        if self.dragging_kpt is not None:
            self.dragging_kpt = None
            self.draw()

    def on_zoom_right(self, event):
        hit_k = self._nearest_kpt(event)
        if hit_k is None:
            return
        self._push_history()
        kx, ky, kv = self.person_items[self.active_person]["keypoints"][hit_k]
        nxt = {2: 1, 1: 0}.get(int(kv), 2)
        self.person_items[self.active_person]["keypoints"][hit_k] = [0.0, 0.0, 0] if nxt == 0 else [kx, ky, nxt]
        self.draw()

    def undo(self):
        if self.history:
            self.person_items = self.history.pop()
            self.draw()

    def reset(self):
        self._push_history()
        self.person_items = copy.deepcopy(self.auto)
        self.draw()

    def discard(self):
        return self.person_items == self.saved or messagebox.askyesno("Chưa lưu", "Bỏ thay đổi ở ảnh này?")

    def move(self, step):
        if 0 <= self.index + step < len(self.items) and self.discard():
            self.index += step
            self.load()

    def close(self):
        if self.discard():
            self.window.destroy()

    def approve(self):
        if self.person_items or messagebox.askyesno("Ảnh trống", "Lưu ảnh này với nhãn không có người?"):
            self._commit(False)

    def skip(self):
        self._commit(True)

    def _commit(self, skip):
        try:
            save_pose_review(self.draft, self.person_items, skip)
        except ValueError as exc:
            messagebox.showerror("Kiểm tra nhãn pose", str(exc))
            return
        if self.index == len(self.items) - 1:
            messagebox.showinfo("Đã lưu", "Đã tới cuối danh sách. Mở lại để duyệt ảnh còn thiếu.")
            self.window.destroy()
        else:
            self.index += 1
            self.load()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--all", action="store_true", help="include previously approved and skipped pose reviews")
    parser.add_argument("--hard-first", action="store_true")
    args = parser.parse_args()
    items = [(s, p) for s, p in pose_frames(args.root, args.split) if args.all or not pose_review_path(p).exists()]
    if not items:
        print("Không còn ảnh pose cần duyệt. Chạy `python -m training.pose_dataset bootstrap` hoặc dùng --all.")
        return
    if args.hard_first:
        items.sort(key=lambda item: -len(read(item[1]).get("flags", [])))
    window = tk.Tk()
    PoseReviewer(window, items)
    window.mainloop()


if __name__ == "__main__":
    main()
