# YOLO26 live object recognition

Local desktop camera app for NVIDIA DGX Spark / GB10. Draws bounding boxes,
class names, confidence scores, and live FPS. Uses pretrained COCO detection
(80 classes), not facial identification or arbitrary custom object recognition.
Camera images are processed locally and are not recorded.

## Demo

Live camera object detection running on the NVIDIA DGX Spark, with bounding
boxes, class labels, confidence scores, and FPS displayed in the app window.

[![YOLO26 live camera object recognition demo](yolo-screenshot.png)](yolo-screenshot.png)

## Compatibility checked on this machine

- Ubuntu 24.04, Linux aarch64, NVIDIA GB10.
- 121 GiB usable RAM (128 GB nominal unified memory): ample for YOLO26 inference.
- NVIDIA driver 580.196.07, CUDA 13.0.
- Existing PyTorch 2.13.0.dev20260521+cu130 and torchvision 0.28.0.dev20260522+cu130.
- Desktop display `:1`, V4L2 camera `/dev/video0`.

Use the working Spark Python environment; the installer reuses its PyTorch via
`--system-site-packages` rather than replacing its CUDA stack. This means the
virtual environment depends on that Python installation remaining available.
Python needs `tkinter`, PyTorch, and torchvision. On a fresh Spark, configure a
Blackwell-compatible PyTorch environment using NVIDIA's supported software first.
On Ubuntu, system Python's Tk support is available through `sudo apt install python3-tk python3-venv`.

## Install

```bash
cd /data/Projects/Yolo-Object-Recognition
bash scripts/install.sh
```

Internet is needed for installation and the first model download. Ultralytics
8.4.226 is pinned (latest published release checked 4 December 2026); the latest
released model family is YOLO26. Default `yolo26n.pt` favors camera responsiveness.
Downloaded weights live in `models/`.

## Start

Run in a terminal on the graphical desktop, with the camera connected:

```bash
cd /data/Projects/Yolo-Object-Recognition
bash scripts/start.sh
```

Press **Esc**, click **Close camera**, or close the window to stop.
Close other camera programs such as Cheese before starting if the camera is busy.
First startup takes longer while downloading weights and warming up CUDA.

```bash
# Other camera, larger model, or CPU fallback
bash scripts/start.sh --camera 1
bash scripts/start.sh --model yolo26s.pt --confidence 0.45
bash scripts/start.sh --device cpu

# Capture one real frame and verify inference without opening a window
bash scripts/start.sh --check
```

The check writes `logs/check.json`. `--device auto` prefers CUDA; `--imgsz 640`
controls inference resolution. `--help` lists options. The live window processes
frames in a background thread and retains only the newest preview.

## Troubleshooting

- **Cannot open camera / no frames:** close other camera apps, verify
  `ls -l /dev/video*`, choose the capture device (some cameras expose a separate
  metadata node), and ensure your desktop user has access. Do not run as root.
- **No display:** run from the logged-in desktop. SSH/headless sessions can use
  `--check` but cannot show the Tk window without a graphical display.
- **CUDA unavailable:** check `nvidia-smi` and
  `.venv/bin/python -c 'import torch; print(torch.cuda.is_available())'`.
  A restricted development sandbox may hide GPU and camera devices; run the start
  command in the host desktop terminal. Use `--device cpu` while diagnosing CUDA.
- **Model download fails:** check internet access and retry.

## References and licensing

- [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/)
- [Ultralytics releases](https://pypi.org/project/ultralytics/)
- [DGX Spark hardware](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)
- [DGX Spark software requirements](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/software-requirements.html)

Ultralytics code/models use AGPL-3.0 or an Enterprise license; review
[Ultralytics licensing](https://www.ultralytics.com/license) before distribution
or commercial integration.
