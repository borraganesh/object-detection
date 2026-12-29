"""Live webcam object detection with YOLO.

Install: python -m pip install opencv-python ultralytics pillow
Run:     python "apps/object detection/object_detection.py"
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO


BG = "#101820"
PANEL = "#18232e"
ACCENT = "#41c7a4"
TEXT = "#f1f5f9"
MUTED = "#9aabba"


class DetectionApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Real-Time Object Detection")
        root.geometry("1040x700")
        root.minsize(760, 520)
        root.configure(bg=BG)

        self.running = False
        self.worker: threading.Thread | None = None
        self.stop_event: threading.Event | None = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_names: list[str] = []
        self.worker_error: str | None = None
        self.photo = None
        self.model_name = tk.StringVar(value="yolov8n.pt")
        self.confidence = tk.DoubleVar(value=0.35)
        self.status = tk.StringVar(value="Ready · choose Start camera to begin")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(30, self._refresh)

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill="x", padx=24, pady=(20, 14))
        tk.Label(top, text="REAL-TIME OBJECT DETECTION", bg=BG, fg=TEXT,
                 font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(top, text="Identify objects in your webcam feed with YOLO.", bg=BG,
                 fg=MUTED, font=("Segoe UI", 11)).pack(anchor="w", pady=(4, 0))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 16))
        video_panel = tk.Frame(body, bg="#080d12", highlightthickness=1,
                               highlightbackground="#263542")
        video_panel.pack(side="left", fill="both", expand=True)
        self.video = tk.Label(video_panel, bg="#080d12", fg=MUTED,
                              text="Camera preview will appear here", font=("Segoe UI", 13))
        self.video.pack(fill="both", expand=True, padx=2, pady=2)

        side = tk.Frame(body, bg=PANEL, width=245)
        side.pack(side="right", fill="y", padx=(14, 0))
        side.pack_propagate(False)
        tk.Label(side, text="SETTINGS", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=16, pady=(18, 14))
        tk.Label(side, text="YOLO model", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 10)).pack(anchor="w", padx=16)
        model = ttk.Combobox(side, textvariable=self.model_name, state="readonly",
                             values=("yolov8n.pt", "yolov8s.pt", "yolo11n.pt"))
        model.pack(fill="x", padx=16, pady=(6, 16))
        tk.Label(side, text="Confidence threshold", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 10)).pack(anchor="w", padx=16)
        tk.Scale(side, from_=0.10, to=0.90, resolution=0.05, orient="horizontal",
                 variable=self.confidence, bg=PANEL, fg=TEXT, troughcolor="#344451",
                 highlightthickness=0, activebackground=ACCENT).pack(fill="x", padx=12, pady=(2, 12))
        self.start_button = tk.Button(side, text="Start camera", command=self.start,
                                      bg=ACCENT, fg="#07130f", activebackground="#65dfbd",
                                      relief="flat", font=("Segoe UI", 10, "bold"), padx=12, pady=9)
        self.start_button.pack(fill="x", padx=16, pady=(4, 8))
        self.stop_button = tk.Button(side, text="Stop camera", command=self.stop,
                                     bg="#293845", fg=TEXT, activebackground="#354959",
                                     relief="flat", font=("Segoe UI", 10), padx=12, pady=9,
                                     state="disabled")
        self.stop_button.pack(fill="x", padx=16)
        tk.Label(side, text="DETECTED OBJECTS", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=16, pady=(24, 8))
        self.objects = tk.Label(side, text="No detections yet", bg=PANEL, fg=MUTED,
                                justify="left", anchor="nw", font=("Segoe UI", 10), wraplength=210)
        self.objects.pack(fill="both", expand=True, padx=16, pady=(0, 12))

        footer = tk.Frame(self.root, bg="#0b1117")
        footer.pack(fill="x", side="bottom")
        tk.Label(footer, textvariable=self.status, bg="#0b1117", fg=MUTED,
                 font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=24, pady=9)

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.stop_event = threading.Event()
        self.worker_error = None
        self.selected_model = self.model_name.get()
        self.selected_confidence = self.confidence.get()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.set("Loading model and opening webcam… first run may download model weights")
        self.worker = threading.Thread(target=self._detect_loop, args=(self.stop_event,), daemon=True)
        self.worker.start()

    def stop(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        self.running = False
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.status.set("Camera stopped")

    def _detect_loop(self, stop_event: threading.Event) -> None:
        camera = None
        try:
            model = YOLO(self.selected_model)
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                raise RuntimeError("Could not open webcam. Check that it is connected and available.")
            while not stop_event.is_set():
                ok, frame = camera.read()
                if not ok:
                    time.sleep(0.03)
                    continue
                frame = cv2.flip(frame, 1)
                result = model.predict(frame, conf=self.selected_confidence, verbose=False)[0]
                names = []
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    label = f"{result.names[cls_id]}  {float(box.conf[0]):.0%}"
                    names.append(result.names[cls_id])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (164, 238, 65), 2)
                    cv2.putText(frame, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.58, (164, 238, 65), 2, cv2.LINE_AA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                with self.lock:
                    self.latest_frame = rgb
                    self.latest_names = names
        except Exception as exc:
            with self.lock:
                self.worker_error = str(exc)
        finally:
            if camera is not None:
                camera.release()

    def _show_error(self, error: str) -> None:
        self.stop()
        self.status.set("Could not start detection")
        messagebox.showerror("Object detection", error, parent=self.root)

    def _refresh(self) -> None:
        with self.lock:
            frame = self.latest_frame
            names = self.latest_names.copy()
            error = self.worker_error
            self.worker_error = None
        if error is not None:
            self._show_error(error)
        if frame is not None:
            image = Image.fromarray(frame)
            width = max(1, self.video.winfo_width() - 8)
            height = max(1, self.video.winfo_height() - 8)
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image)
            self.video.configure(image=self.photo, text="")
            if names:
                counts: dict[str, int] = {}
                for name in names:
                    counts[name] = counts.get(name, 0) + 1
                self.objects.configure(text="\n".join(f"•  {name}  ×{count}" for name, count in counts.items()), fg=TEXT)
            else:
                self.objects.configure(text="No objects detected", fg=MUTED)
            if self.running:
                self.status.set(f"Live · {len(names)} object{'s' if len(names) != 1 else ''} detected")
        self.root.after(30, self._refresh)

    def close(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    DetectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
