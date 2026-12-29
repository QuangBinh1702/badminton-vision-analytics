"""Review YOLO proposals on the local machine. No server or cloud account needed."""
from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from PIL import Image, ImageTk

from .dataset import DEFAULT_ROOT, SPLITS, frames, read, save_review


def hit(boxes, x, y):
    """Prefer the smaller person where two players overlap."""
    return min((i for i, (l, t, r, b) in enumerate(boxes) if l <= x <= r and t <= y <= b),
               key=lambda i: (boxes[i][2]-boxes[i][0]) * (boxes[i][3]-boxes[i][1]), default=None)


class Reviewer:
    def __init__(self, window, items):
        self.window, self.items, self.index = window, items, 0
        window.title("Cầu lông • Duyệt nhãn người")
        window.geometry(f"{int(window.winfo_screenwidth()*.9)}x{int(window.winfo_screenheight()*.85)}")
        self.title = tk.Label(window, anchor="w", padx=10, pady=6)
        self.title.pack(fill="x")
        bar = tk.Frame(window)
        bar.pack(side="bottom", fill="x")
        actions = [("Enter · Lưu và tiếp", self.approve), ("S · Loại ảnh", self.skip),
                   ("Z · Hoàn tác", self.undo), ("R · Nhãn máy", self.reset),
                   ("← Trước", lambda: self.move(-1)), ("Sau →", lambda: self.move(1))]
        for text, command in actions:
            tk.Button(bar, text=text, command=command).pack(side="left", padx=3, pady=4)
        tk.Label(window, text="Kéo chuột trái để vẽ  •  Chuột phải xóa khung xanh  •  "
                 "Nhấp khung vàng để thêm  •  Chỉ khung xanh được lưu").pack(side="bottom")
        self.canvas = tk.Canvas(window, bg="#14202a", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(expand=True, fill="both")
        for key, (_, command) in zip(("Return", "s", "z", "r", "Left", "Right"), actions):
            window.bind(f"<{key}>", lambda event, fn=command: fn())
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<Button-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        self.canvas.bind("<Button-3>", self.remove)
        self.load()

    def load(self):
        self.meta, self.draft = self.items[self.index]
        info = read(self.draft)
        self.flags = ", ".join(info["flags"]) or "normal"
        self.seconds = info["seconds"]
        self.image = Image.open(self.draft.with_suffix(".jpg")).convert("RGB")
        self.auto = [b[:4] for b in info["proposals"] if b[4] >= .25]
        self.weak = [b[:4] for b in info["proposals"] if b[4] < .25]
        path = self.draft.with_suffix(".review")
        item = read(path) if path.exists() else {"boxes": self.auto, "status": "pending"}
        self.saved, self.state = item["boxes"], item["status"]
        self.boxes, self.history, self.origin = self.saved.copy(), [], None
        self.resize()

    def resize(self, event=None):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale = min(w / self.image.width, h / self.image.height)
        self.w, self.h = max(1, int(self.image.width*scale)), max(1, int(self.image.height*scale))
        self.left, self.top = (w-self.w)//2, (h-self.h)//2
        self.photo = ImageTk.PhotoImage(self.image.resize((self.w, self.h)))
        self.canvas.delete("all")
        self.canvas.create_image(self.left, self.top, image=self.photo, anchor="nw")
        self.draw()

    def draw(self):
        self.canvas.delete("box")
        for box in self.weak:
            if box not in self.boxes:
                self.rectangle(box, "#ffca28", dash=(4, 3))
        for box in self.boxes:
            self.rectangle(box, "#38ff8c")
        self.title.config(text=f"{self.index+1}/{len(self.items)}   {self.meta['split']}   "
                          f"{self.meta['name']}   {self.seconds:.1f}s   {self.flags}   "
                          f"{len(self.boxes)} người   {self.state}{' *' if self.boxes != self.saved else ''}")

    def rectangle(self, box, color, **options):
        l, t, r, b = box
        self.canvas.create_rectangle(self.left+l*self.w, self.top+t*self.h, self.left+r*self.w,
                                     self.top+b*self.h, tags="box", outline=color, width=2, **options)

    def point(self, event):
        return (min(1, max(0, (event.x-self.left)/self.w)), min(1, max(0, (event.y-self.top)/self.h)))

    def start(self, event):
        self.origin = self.point(event)

    def drag(self, event):
        if self.origin is not None:
            self.draw()
            self.rectangle((*self.origin, *self.point(event)), "white")

    def finish(self, event):
        if self.origin is None:
            return
        x, y = self.point(event)
        u, v = self.origin
        self.origin = None
        if abs(x-u)*self.w >= 3 and abs(y-v)*self.h >= 3:
            self.change(self.boxes + [[min(x,u), min(y,v), max(x,u), max(y,v)]])
        else:
            i = hit(self.weak, x, y)
            if i is not None and self.weak[i] not in self.boxes:
                self.change(self.boxes + [self.weak[i]])
        self.draw()

    def remove(self, event):
        i = hit(self.boxes, *self.point(event))
        if i is not None:
            self.change(self.boxes[:i] + self.boxes[i+1:])

    def change(self, boxes):
        self.history.append(self.boxes)
        self.boxes = boxes
        self.draw()

    def undo(self):
        if self.history:
            self.boxes = self.history.pop()
            self.draw()

    def reset(self):
        self.change(self.auto.copy())

    def discard(self):
        return self.boxes == self.saved or messagebox.askyesno("Chưa lưu", "Bỏ thay đổi ở ảnh này?")

    def move(self, step):
        if 0 <= self.index+step < len(self.items) and self.discard():
            self.index += step
            self.load()

    def close(self):
        if self.discard():
            self.window.destroy()

    def approve(self):
        if self.boxes or messagebox.askyesno("Ảnh trống", "Lưu ảnh này với nhãn không có người?"):
            self.commit(False)

    def skip(self):
        self.commit(True)

    def commit(self, skip):
        try:
            save_review(self.draft, self.boxes, skip)
        except ValueError as exc:
            messagebox.showerror("Kiểm tra nhãn", str(exc))
            return
        if self.index == len(self.items)-1:
            messagebox.showinfo("Đã lưu", "Đã tới cuối danh sách. Mở lại để duyệt ảnh còn thiếu.")
            self.window.destroy()
        else:
            self.index += 1
            self.load()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--all", action="store_true", help="include previously approved and skipped images")
    parser.add_argument("--hard-first", action="store_true")
    args = parser.parse_args()
    items = [(s, p) for s, p in frames(args.root, args.split) if args.all or not p.with_suffix(".review").exists()]
    if not items:
        print("Không còn ảnh cần duyệt. Dùng --all để mở lại ảnh đã xử lý.")
        return
    if args.hard_first:
        items.sort(key=lambda item: -len(read(item[1])["flags"]))
    window = tk.Tk()
    Reviewer(window, items)
    window.mainloop()


if __name__ == "__main__":
    main()
