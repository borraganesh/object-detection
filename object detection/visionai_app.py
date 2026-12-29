"""VisionAI: a modern Tkinter dashboard for live YOLO webcam detection.

Run with: python visionai_app.py
Dependencies are the same as object_detection.py: opencv-python, ultralytics, pillow.
"""
from __future__ import annotations

import threading
import time
import tkinter as tk
from collections import Counter
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO

BG, PANEL, CARD = "#0b1017", "#111923", "#141f2b"
BORDER, ALT = "#263545", "#182432"
CYAN, TEXT, MUTED, DIM = "#36d6cb", "#ecf3f8", "#8da0b2", "#5c7082"


class VisionAI:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("VisionAI | Real-Time Object Detection")
        root.geometry("1260x820")
        root.minsize(960, 660)
        root.configure(bg=BG)
        self.lock = threading.Lock()
        self.running = False
        self.stop_event = None
        self.latest_frame = None
        self.latest_objects = []
        self.error = None
        self.photo = None
        self.model = tk.StringVar(value="yolov8n.pt")
        self.confidence = tk.DoubleVar(value=.35)
        self.confidence_value = .35
        self.conf_label = tk.StringVar(value="35%")
        self.camera_status = tk.StringVar(value="Inactive")
        self.engine_status = tk.StringVar(value="Idle")
        self.fps_label = tk.StringVar(value="—")
        self.app_status = tk.StringVar(value="Ready")
        self.last_refresh = None
        self.fps = 0
        self._styles()
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(30, self.refresh)

    def label(self, parent, text, color=TEXT, size=10, bold=False, **kw):
        return tk.Label(parent, text=text, bg=kw.pop("bg", parent.cget("bg")), fg=color,
                        font=("Segoe UI", size, "bold" if bold else "normal"), **kw)

    def card(self, parent):
        border = tk.Frame(parent, bg=BORDER, padx=1, pady=1)
        inner = tk.Frame(border, bg=CARD)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        return border, inner

    def _styles(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure("Vision.TCombobox", fieldbackground=ALT, background=ALT, foreground=TEXT,
                    arrowcolor=CYAN, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=9)
        s.map("Vision.TCombobox", fieldbackground=[("readonly", ALT)], foreground=[("readonly", TEXT)])

    def _build(self):
        header = tk.Frame(self.root, bg=BG, height=76)
        header.pack(fill="x", padx=28, pady=(14, 12)); header.pack_propagate(False)
        icon = tk.Canvas(header, width=46, height=46, bg=BG, highlightthickness=0)
        icon.pack(side="left", padx=(0, 12), pady=5)
        icon.create_oval(3, 3, 43, 43, fill="#12323a", outline="#1d6670")
        icon.create_text(23, 23, text="◈", fill=CYAN, font=("Segoe UI Symbol", 23, "bold"))
        name = tk.Frame(header, bg=BG); name.pack(side="left", pady=7)
        self.label(name, "VisionAI", size=17, bold=True).pack(anchor="w")
        self.label(name, "REAL-TIME OBJECT DETECTION", MUTED, 8, True).pack(anchor="w")
        stat = tk.Frame(header, bg=BG); stat.pack(side="right", pady=18)
        dot = tk.Canvas(stat, width=12, height=12, bg=BG, highlightthickness=0); dot.pack(side="left", padx=7)
        dot.create_oval(2, 2, 10, 10, fill="#51d6a6", outline="")
        self.label(stat, "SYSTEM READY", MUTED, 9, True).pack(side="left")
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x", padx=28, pady=(0, 18))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=28)
        body.grid_columnconfigure(0, weight=3, uniform="main")
        body.grid_columnconfigure(1, weight=1, minsize=300, uniform="main")
        body.grid_rowconfigure(0, weight=1)
        border, preview = self.card(body)
        border.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        preview.configure(bg="#080d13")
        top = tk.Frame(preview, bg="#0d151e", height=46); top.pack(fill="x"); top.pack_propagate(False)
        self.label(top, "LIVE CAMERA", MUTED, 9, True).pack(side="left", padx=16, pady=14)
        self.live = self.label(top, "●  STANDBY", DIM, 8, True); self.live.pack(side="right", padx=16)
        host = tk.Frame(preview, bg="#080d13"); host.pack(fill="both", expand=True, padx=1, pady=1)
        self.video = tk.Label(host, bg="#080d13", fg=MUTED, justify="center", font=("Segoe UI", 11))
        self.video.pack(fill="both", expand=True); self.empty_preview()
        overlay = tk.Frame(preview, bg="#111c27", highlightthickness=1, highlightbackground=BORDER)
        overlay.place(relx=.035, rely=.965, anchor="sw")
        self.label(overlay, "PROCESSING", MUTED, 8, True).pack(side="left", padx=(11, 6), pady=8)
        self.label(overlay, "", CYAN, 9, True, textvariable=self.fps_label).pack(side="left", padx=(0, 12))
        self.label(overlay, "YOLO · LIVE INFERENCE", MUTED, 8).pack(side="left", padx=(0, 12))

        side = tk.Frame(body, bg=BG); side.grid(row=0, column=1, sticky="nsew")
        self.label(side, "CONTROL CENTER", MUTED, 9, True).pack(anchor="w", pady=(2, 12))
        _, m = self.card(side); m.pack(fill="x", pady=(0, 12))
        self.label(m, "Model configuration", size=11, bold=True).pack(anchor="w", padx=14, pady=(13, 2))
        self.label(m, "Select an inference model", MUTED, 9).pack(anchor="w", padx=14, pady=(0, 9))
        self.combo = ttk.Combobox(m, textvariable=self.model, state="readonly", style="Vision.TCombobox",
                                  values=("yolov8n.pt", "yolov8s.pt", "yolo11n.pt"))
        self.combo.pack(fill="x", padx=13); self.combo.bind("<<ComboboxSelected>>", self.model_changed)
        self.model_info = self.label(m, "YOLOv8 Nano · Fastest, real-time optimized", MUTED, 8, wraplength=260, justify="left")
        self.model_info.pack(anchor="w", padx=14, pady=(8, 13))

        _, d = self.card(side); d.pack(fill="x", pady=(0, 12))
        self.label(d, "Detection settings", size=11, bold=True).pack(anchor="w", padx=14, pady=(13, 10))
        row = tk.Frame(d, bg=CARD); row.pack(fill="x", padx=14)
        self.label(row, "Confidence threshold", MUTED, 9).pack(side="left")
        self.label(row, "", CYAN, 10, True, textvariable=self.conf_label).pack(side="right")
        tk.Scale(d, from_=.1, to=.9, resolution=.01, orient="horizontal", variable=self.confidence,
                 command=self.conf_changed, showvalue=False, bg=CARD, fg=TEXT, troughcolor="#263948",
                 highlightthickness=0, activebackground="#5cebe0", bd=0).pack(fill="x", padx=9, pady=(2, 0))
        self.label(d, "Lower values detect more objects", DIM, 8).pack(anchor="w", padx=14, pady=(0, 12))

        _, c = self.card(side); c.pack(fill="x", pady=(0, 12))
        self.label(c, "Camera controls", size=11, bold=True).pack(anchor="w", padx=14, pady=(13, 11))
        self.start_btn = tk.Button(c, text="▶   Start camera", command=self.start, bg=CYAN, fg="#071513",
                                   activebackground="#5cebe0", relief="flat", bd=0,
                                   font=("Segoe UI", 10, "bold"), pady=10, cursor="hand2")
        self.start_btn.pack(fill="x", padx=13, pady=(0, 7))
        self.stop_btn = tk.Button(c, text="■   Stop camera", command=self.stop, bg=ALT, fg=MUTED,
                                  activebackground="#263747", relief="flat", bd=0,
                                  font=("Segoe UI", 10, "bold"), pady=9, cursor="hand2", state="disabled")
        self.stop_btn.pack(fill="x", padx=13, pady=(0, 13))

        _, o = self.card(side); o.pack(fill="both", expand=True)
        tr = tk.Frame(o, bg=CARD); tr.pack(fill="x", padx=14, pady=(12, 8))
        self.label(tr, "Detected objects", size=11, bold=True).pack(side="left")
        self.badge = tk.Label(tr, text="0", bg="#17323a", fg=CYAN, font=("Segoe UI", 8, "bold"), padx=8, pady=3)
        self.badge.pack(side="right")
        tk.Frame(o, bg=BORDER, height=1).pack(fill="x", padx=13)
        self.object_list = tk.Frame(o, bg=CARD); self.object_list.pack(fill="both", expand=True, padx=13, pady=5)
        self.empty_objects()

        footer = tk.Frame(self.root, bg="#0e151d", height=42); footer.pack(side="bottom", fill="x", pady=(14, 0)); footer.pack_propagate(False)
        self.status_item(footer, "CAMERA", self.camera_status).pack(side="left", padx=(28, 18), pady=10)
        self.status_item(footer, "ENGINE", self.engine_status).pack(side="left", padx=18, pady=10)
        self.status_item(footer, "FPS", self.fps_label).pack(side="left", padx=18, pady=10)
        self.status_item(footer, "MODEL", self.model).pack(side="left", padx=18, pady=10)
        self.label(footer, "", MUTED, 8, textvariable=self.app_status).pack(side="right", padx=28)

    def status_item(self, parent, title, var):
        f = tk.Frame(parent, bg="#0e151d")
        self.label(f, title, DIM, 7, True).pack(side="left", padx=(0, 5))
        self.label(f, "", MUTED, 8, textvariable=var).pack(side="left")
        return f

    def empty_preview(self):
        self.video.configure(image="", text="◉\n\nCamera is currently inactive\n\nStart the camera to begin real-time object detection")

    def empty_objects(self):
        for w in self.object_list.winfo_children(): w.destroy()
        self.label(self.object_list, "◎", DIM, 22).pack(pady=(9, 2))
        self.label(self.object_list, "No objects detected", MUTED, 9, True).pack()
        self.label(self.object_list, "Detected classes will appear here", DIM, 8).pack(pady=(3, 8))
        self.badge.configure(text="0")

    def conf_changed(self, _=None):
        self.confidence_value = float(self.confidence.get())
        self.conf_label.set(f"{self.confidence_value:.0%}")

    def model_changed(self, _=None):
        descriptions = {"yolov8n.pt": "YOLOv8 Nano · Fastest, real-time optimized",
                        "yolov8s.pt": "YOLOv8 Small · Higher accuracy, more compute",
                        "yolo11n.pt": "YOLO11 Nano · Latest generation, compact"}
        self.model_info.configure(text=descriptions.get(self.model.get(), "YOLO model selected"))
        if self.running:
            self.stop(); self.app_status.set("Model changed · restart camera to load selected model")

    def start(self):
        if self.running: return
        self.running = True; self.stop_event = threading.Event()
        with self.lock: self.error = None; self.latest_frame = None; self.latest_objects = []
        selected = self.model.get()
        self.camera_status.set("Starting…"); self.engine_status.set("Loading model…")
        self.app_status.set("Initializing model and webcam…")
        self.live.configure(text="◌  CONNECTING", fg=CYAN)
        self.start_btn.configure(state="disabled", text="◌   Starting…", bg="#1d6263", fg=TEXT)
        self.stop_btn.configure(state="normal", fg=TEXT)
        self.last_refresh = time.perf_counter()
        threading.Thread(target=self.worker, args=(self.stop_event, selected), daemon=True).start()

    def stop(self):
        if self.stop_event: self.stop_event.set()
        self.running = False; self.camera_status.set("Inactive"); self.engine_status.set("Idle")
        self.live.configure(text="●  STANDBY", fg=DIM)
        self.start_btn.configure(state="normal", text="▶   Start camera", bg=CYAN, fg="#071513")
        self.stop_btn.configure(state="disabled", fg=MUTED)
        self.app_status.set("Camera stopped"); self.photo = None; self.empty_preview(); self.empty_objects()

    def worker(self, event, selected):
        camera = None
        try:
            model = YOLO(selected)
            camera = cv2.VideoCapture(0)
            if not camera.isOpened(): raise RuntimeError("Could not open webcam. Check that it is connected and available.")
            while not event.is_set():
                ok, frame = camera.read()
                if not ok: time.sleep(.03); continue
                frame = cv2.flip(frame, 1)
                result = model.predict(frame, conf=self.confidence_value, verbose=False)[0]
                found = []
                for box in result.boxes:
                    cls = int(box.cls[0]); conf = float(box.conf[0]); name = result.names[cls]
                    found.append((name, conf))
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (203,214,54), 2)
                    cv2.putText(frame, f"{name}  {conf:.0%}", (x1,max(22,y1-8)), cv2.FONT_HERSHEY_SIMPLEX,.58,(203,214,54),2,cv2.LINE_AA)
                with self.lock:
                    self.latest_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB); self.latest_objects = found
        except Exception as exc:
            with self.lock: self.error = str(exc)
        finally:
            if camera is not None: camera.release()

    def render_objects(self, found):
        for w in self.object_list.winfo_children(): w.destroy()
        counts = Counter(name for name, _ in found); best = {}
        for name, conf in found: best[name] = max(best.get(name, 0), conf)
        self.badge.configure(text=str(len(found)))
        if not found: self.empty_objects(); return
        colors = (CYAN, "#8a7cf5", "#5d9bf6", "#e5ab5d")
        for i, (name, count) in enumerate(counts.most_common()):
            row = tk.Frame(self.object_list, bg=CARD); row.pack(fill="x", pady=5)
            dot = tk.Canvas(row, width=12, height=12, bg=CARD, highlightthickness=0); dot.pack(side="left", padx=(1,7))
            dot.create_oval(2,2,10,10,fill=colors[i%len(colors)],outline="")
            info = tk.Frame(row, bg=CARD); info.pack(side="left", fill="x", expand=True)
            self.label(info, name.title(), size=9, bold=True).pack(anchor="w")
            self.label(info, f"{best[name]:.0%} confidence", MUTED, 8).pack(anchor="w")
            self.label(row, f"× {count}", CYAN, 9, True).pack(side="right")

    def refresh(self):
        with self.lock:
            frame, found, error = self.latest_frame, self.latest_objects.copy(), self.error
            self.error = None
        if error and self.running:
            self.stop(); self.app_status.set("Could not start detection")
            messagebox.showerror("VisionAI · Camera or model error", error, parent=self.root)
        if frame is not None and self.running:
            now = time.perf_counter()
            if self.last_refresh: self.fps = .82*self.fps + .18/(now-self.last_refresh) if self.fps else 1/(now-self.last_refresh)
            self.last_refresh = now; self.fps_label.set(f"{self.fps:.0f}")
            image = Image.fromarray(frame); image.thumbnail((max(1,self.video.winfo_width()-8),max(1,self.video.winfo_height()-8)),Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image); self.video.configure(image=self.photo,text="")
            self.camera_status.set("Connected"); self.engine_status.set("Detecting")
            self.live.configure(text="●  LIVE", fg="#51d6a6")
            self.app_status.set(f"Live · {len(found)} object{'s' if len(found)!=1 else ''} detected")
            self.render_objects(found)
        self.root.after(30, self.refresh)

    def close(self):
        if self.stop_event: self.stop_event.set()
        self.root.destroy()


def main():
    root = tk.Tk(); VisionAI(root); root.mainloop()


if __name__ == "__main__": main()
