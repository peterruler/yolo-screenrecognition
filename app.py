"""Local YOLO26 camera viewer. Images stay on this machine."""
import argparse
import json
import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))

import cv2
import torch
from PIL import Image, ImageTk
from ultralytics import YOLO


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="yolo26n.pt", help="YOLO weights filename or path")
    parser.add_argument("--device", default="auto", help="auto, cpu, or CUDA index such as 0")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--check", action="store_true", help="Check camera and inference without opening a window")
    args = parser.parse_args()
    if not 0 < args.confidence <= 1 or args.imgsz < 32:
        parser.error("confidence must be in (0,1] and imgsz must be >=32")
    return args


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open /dev/video{index}. Close other camera apps (such as Cheese), check permissions, or use --camera 1.")
    return cap


def run(args):
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    weights = Path(args.model)
    if weights.parent == Path("."):
        weights = ROOT / "models" / weights
    weights.parent.mkdir(parents=True, exist_ok=True)

    def predict(model, frame):
        return model.predict(frame, device=device, conf=args.confidence, imgsz=args.imgsz, verbose=False)[0]

    if args.check:
        model = YOLO(str(weights))
        cap = open_camera(args.camera)
        try:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera opened but returned no image; it may be in use.")
            result = predict(model, frame)
            report = {"model": str(weights), "torch": torch.__version__, "device": device,
                      "gpu": torch.cuda.get_device_name(0) if device != "cpu" else None,
                      "frame_shape": list(frame.shape), "detections": len(result.boxes),
                      "inference_ms": result.speed["inference"]}
            (ROOT / "logs").mkdir(exist_ok=True)
            (ROOT / "logs" / "check.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2))
        finally:
            cap.release()
        return

    window = tk.Tk()
    window.title("YOLO26 | Live object recognition")
    window.geometry("1100x760")
    window.configure(bg="#101827")
    ttk.Label(window, text="YOLO26  |  Live object recognition", font=("Sans", 20, "bold")).pack(pady=12)
    status = tk.StringVar(value=f"Loading {weights.name} on {device}... First launch downloads weights.")
    ttk.Label(window, textvariable=status, wraplength=1000).pack(pady=8)
    view = tk.Label(window, bg="#101827", text="Starting camera...", fg="white")
    view.pack(fill="both", expand=True, padx=16, pady=8)
    ttk.Label(window, text="Live local camera | COCO 80 object classes | Press Esc or Close to stop").pack(pady=8)
    stopped = threading.Event()
    frames = queue.Queue(maxsize=1)

    def publish(item):
        try:
            frames.get_nowait()
        except queue.Empty:
            pass
        frames.put_nowait(item)

    def worker():
        cap = None
        try:
            model = YOLO(str(weights))
            cap = open_camera(args.camera)
            while not stopped.is_set():
                start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames. Close other camera apps and restart.")
                result = predict(model, frame)
                rgb = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
                fps = 1 / max(time.perf_counter() - start, 1e-6)
                publish((rgb, f"{weights.name} | {'CUDA / ' + torch.cuda.get_device_name(0) if device != 'cpu' else 'CPU'} | {fps:.1f} FPS | {len(result.boxes)} objects | confidence >= {args.confidence:.0%}"))
        except Exception as exc:
            publish((None, str(exc)))
        finally:
            if cap is not None:
                cap.release()

    def refresh():
        try:
            rgb, message = frames.get_nowait()
            status.set(message)
            if rgb is not None:
                image = Image.fromarray(rgb)
                image.thumbnail((max(view.winfo_width(), 320), max(view.winfo_height(), 240)))
                view.image = ImageTk.PhotoImage(image)
                view.configure(image=view.image, text="")
            else:
                view.configure(text="Camera unavailable - see the message above")
        except queue.Empty:
            pass
        if not stopped.is_set():
            window.after(20, refresh)

    def close(event=None):
        stopped.set()
        window.destroy()

    window.protocol("WM_DELETE_WINDOW", close)
    window.bind("<Escape>", close)
    ttk.Button(window, text="Close camera", command=close).pack(side="bottom", pady=8, before=view)
    threading.Thread(target=worker, daemon=True).start()
    refresh()
    window.mainloop()


if __name__ == "__main__":
    run(arguments())
