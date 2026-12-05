# Autonomous Driving Perception Using YOLO26

A Python computer-vision project that uses **Ultralytics YOLO26** and **OpenCV** to analyse road images, videos, webcams, and supported video streams.

The project demonstrates object detection, multi-object tracking, instance segmentation, semantic segmentation, monocular depth estimation, human pose estimation, oriented bounding-box (OBB) detection, and a combined segmentation-plus-depth view.

> **Safety notice:** This is an educational perception prototype. It does not steer, accelerate, brake, or control a vehicle. Do not use its predictions for real-world driving or safety decisions. A real autonomous-driving system requires validated sensors, calibration, sensor fusion, localization, prediction, planning, control, redundancy, and safety engineering.

## Project files

```text
autonomous_driving_yolo26_project/
├── autonomous_driving_yolo26.py   # Main program for all supported modes
├── road_dataset.yaml              # Example custom object-detection dataset config
└── README.md                      # This guide
```

## 1. Features and modes

Run the same Python file with a different `--task` value:

| Mode | What it does | Default checkpoint |
|---|---|---|
| `detect` | Detects objects and draws bounding boxes, class names, and confidence scores. | `yolo26n.pt` |
| `track` | Detects objects and assigns tracking IDs across video frames using a tracker. This is the default mode. | `yolo26n.pt` |
| `segment` | Produces an instance mask for each detected object. | `yolo26n-seg.pt` |
| `semantic` | Assigns a class label to each image pixel and overlays the result on the frame. | `yolo26n-sem.pt` |
| `depth` | Predicts a dense monocular depth map and displays it beside the original frame. | `yolo26n-depth.pt` |
| `pose` | Predicts human body keypoints. | `yolo26n-pose.pt` |
| `obb` | Detects rotated objects with oriented bounding boxes. | `yolo26n-obb.pt` |
| `fusion` | Runs instance segmentation and depth estimation on the same frame, then displays a median depth estimate inside each detected instance mask. | `yolo26n-seg.pt` plus `yolo26n-depth.pt` |

YOLO26 also has an image-classification model family, but **image classification is not implemented as a mode in this particular script**.

### YOLO26 architecture concepts

The pretrained YOLO26 checkpoints contain the model architecture. The script loads the checkpoints through the Ultralytics API; it does not manually build the neural-network layers.

At a conceptual level, the detection model processes an image through:

```text
Input frame
    ↓
Backbone — extracts visual features
    ↓
Neck — combines features at multiple scales
    ↓
Detection head — predicts classes, boxes, and confidence scores
    ↓
Post-processing / tracking (depending on the selected mode)
    ↓
Annotated output
```

The backbone, neck, and task-specific head are implemented inside the YOLO26 model. Their exact blocks and connections are model-version-specific. This script uses task-specific pretrained weights rather than reimplementing modules such as C3k2, SPPF, C2PSA, FPN, or PAN manually.

## 2. Requirements

- Python 3.10 or newer is recommended.
- A Windows, Linux, or macOS computer.
- Internet access on the first run so Ultralytics can download the requested model weights.
- A video file, image file, webcam, or supported stream URL.
- CPU is supported. A compatible NVIDIA GPU can accelerate inference when the correct PyTorch/CUDA environment is installed.

## 3. Installation

Open a terminal in this project folder and create a virtual environment (recommended).

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --upgrade ultralytics opencv-python numpy
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --upgrade ultralytics opencv-python numpy
```

The script imports `ultralytics`, `opencv-python`, and `numpy`. PyTorch is installed as a dependency of the Ultralytics package; for GPU use, make sure the installed PyTorch build is compatible with your CUDA driver and runtime.

## 4. Quick start

Place a video named `traffic.mp4` in the project folder, then run:

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task track --show
```

The first run may download `yolo26n.pt` automatically. The window displays annotated frames. Press **Q** to stop.

### Use a webcam

```bash
python autonomous_driving_yolo26.py --source 0 --task track --show
```

`0` usually means the default webcam. Use `1` or another device index for a different camera.

### Use an image

```bash
python autonomous_driving_yolo26.py --source road.jpg --task detect --show
```

### Use a stream URL

```bash
python autonomous_driving_yolo26.py --source "rtsp://YOUR_CAMERA_STREAM" --task track --show
```

Replace the example stream URL with a URL you are authorised to access.

## 5. Run each mode

Use the following commands from the project folder. Replace `traffic.mp4` with your own file or camera source.

```bash
# Object detection
python autonomous_driving_yolo26.py --source traffic.mp4 --task detect --show

# Object detection + tracking IDs
python autonomous_driving_yolo26.py --source traffic.mp4 --task track --show

# Instance segmentation
python autonomous_driving_yolo26.py --source traffic.mp4 --task segment --show

# Semantic segmentation
python autonomous_driving_yolo26.py --source traffic.mp4 --task semantic --show

# Monocular depth estimation
python autonomous_driving_yolo26.py --source traffic.mp4 --task depth --show

# Human pose estimation
python autonomous_driving_yolo26.py --source traffic.mp4 --task pose --show

# Oriented bounding-box detection (best suited to a suitable OBB dataset/source)
python autonomous_driving_yolo26.py --source aerial_traffic.mp4 --task obb --show

# Instance masks with per-instance median depth estimates
python autonomous_driving_yolo26.py --source traffic.mp4 --task fusion --show
```

Each task uses a separate task-specific checkpoint. The program downloads the selected default checkpoint on first use if it is not already available locally.

### Important notes about task modes

- **Detection / tracking / instance segmentation:** With the default COCO-pretrained weights, the script applies a preselected class filter for common road-scene objects and selected animals. Use `--all-classes` to disable this filter and show every class supported by the loaded COCO checkpoint.
- **Custom weights:** When `--weights` is supplied, the default COCO class filter is not applied because a custom model may use a different class order.
- **Pose:** The default COCO pose checkpoint is filtered to the person class.
- **Semantic and depth:** These produce dense pixel-level outputs, not ordinary object bounding-box detections. The CSV may therefore contain only its header for these modes.
- **OBB:** The default OBB checkpoint has its own training classes. For road-specific rotated detections, train or select an OBB checkpoint using a suitable annotated road/aerial dataset.
- **Fusion:** The script loads an instance-segmentation checkpoint and an additional default `yolo26n-depth.pt` checkpoint. If `--weights` is supplied in fusion mode, it replaces the segmentation checkpoint only; the depth checkpoint remains `yolo26n-depth.pt`.

## 6. Confidence, IoU, and NMS-free inference

### Confidence threshold

`--conf` filters out low-confidence object predictions. Its value must be between `0` and `1`.

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task detect --conf 0.35 --show
```

A higher confidence threshold usually produces fewer predictions. It can also remove valid objects, so choose it using validation data.

### IoU threshold for traditional NMS

`--iou` sets the IoU threshold used by the traditional NMS path for supported detection-style tasks.

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task detect --conf 0.25 --iou 0.50 --show
```

In traditional NMS, boxes with overlap above the configured threshold may be suppressed as duplicates. This is a post-processing setting; it is not the same as the model's confidence threshold.

### YOLO26 NMS-free path

YOLO26 supports an end-to-end one-to-one inference path that does not use traditional NMS. Select it with `--nms-free`:

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task detect --nms-free --show
```

It can also be used with the script's supported detection-style modes, such as tracking, segmentation, pose, OBB, and fusion, when the selected model supports the end-to-end head:

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task track --nms-free --show
```

The script does not allow `--nms-free` with `semantic` or `depth` mode because those modes do not use the detection-style box head. In NMS-free mode, the traditional IoU-based suppression stage is bypassed; `--iou` therefore does not perform the usual NMS filtering.

## 7. Select CPU or GPU

### CPU

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task track --device cpu --show
```

### First CUDA GPU

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task track --device 0 --show
```

Omit `--device` to let Ultralytics select an available device automatically. GPU execution requires a compatible PyTorch/CUDA installation.

## 8. Output files

By default, the script creates:

```text
runs/
└── autonomous_driving/
    ├── annotated_output.mp4
    └── detections.csv
```

- `annotated_output.mp4` contains the rendered output frames.
- `detections.csv` contains one row per detected box, where boxes are available. Its columns are `frame`, `time_seconds`, `track_id`, `class_id`, `class_name`, `confidence`, `x1`, `y1`, `x2`, and `y2`.
- `track_id` is populated when tracking produces an ID. For plain detection it is empty.
- `x1`, `y1`, `x2`, and `y2` are pixel coordinates in the source frame.
- `time_seconds` is calculated from the frame number and the source frame rate.
- Depth mode saves a side-by-side view of the original frame and the colourized depth map.

Change the output directory or filename:

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task track --output-dir outputs/jaipur --output-name jaipur_track.mp4
```

Do not save an output video or CSV:

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task detect --show --no-save
```

For a computer without a graphical desktop, omit `--show` and use the saved output files.

## 9. Train on a custom road dataset

The supplied `road_dataset.yaml` is a **template for object detection**. It expects this directory structure:

```text
road_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/       # optional
└── labels/
    ├── train/
    ├── val/
    └── test/       # optional
```

Each image must have a matching YOLO-format label file with the same base filename. A detection label row uses:

```text
class_id x_center y_center width height
```

The coordinates and dimensions are normalized to the image width and height, and each value is normally between `0` and `1`.

The sample `road_dataset.yaml` defines these class IDs:

```yaml
names:
  0: car
  1: truck
  2: bus
  3: motorcycle
  4: bicycle
  5: pedestrian
  6: pothole
  7: traffic_cone
  8: ambulance
```

Your annotation tool's class IDs must match this order exactly. Change the names and dataset paths if your dataset uses different classes. Only include categories that are genuinely annotated in your dataset.

Train a detection model:

```bash
python autonomous_driving_yolo26.py --task detect --train-data road_dataset.yaml --epochs 100 --batch 16 --device 0
```

For CPU training, use `--device cpu` and consider reducing `--batch` to fit available memory.

The script prints the expected path to the best checkpoint, generally similar to:

```text
runs/train/yolo26_detect/weights/best.pt
```

Use your actual printed checkpoint path for inference:

```bash
python autonomous_driving_yolo26.py --source traffic.mp4 --task detect --weights runs/train/yolo26_detect/weights/best.pt --show
```

### Training other task types

The `--train-data` option trains the model selected by `--task`. However, each task needs correctly prepared annotations and a dataset YAML in the format expected by that task:

- Detection requires bounding-box labels.
- Instance segmentation requires polygon/mask labels.
- Pose requires keypoint labels.
- OBB requires oriented-box labels.
- Semantic segmentation requires semantic masks.
- Depth estimation requires the supported depth training targets/data format.

The included `road_dataset.yaml` is only a detection template. Do not use it unchanged to train segmentation, pose, semantic, depth, or OBB models.

## 10. Command-line options

| Option | Default | Purpose |
|---|---|---|
| `--source` | `traffic.mp4` | Image, video, webcam index such as `0`, or stream URL. |
| `--task` | `track` | One of `detect`, `track`, `segment`, `semantic`, `depth`, `pose`, `obb`, `fusion`. |
| `--weights` | Task default | Optional custom `.pt` checkpoint for the selected model. |
| `--imgsz` | `640` (`768` for depth) | Inference image size. |
| `--conf` | `0.25` | Minimum object confidence for detection-style tasks. |
| `--iou` | `0.50` | IoU threshold for traditional NMS. |
| `--nms-free` | Off | Select YOLO26's one-to-one NMS-free inference path where supported. |
| `--tracker` | `botsort.yaml` | Tracker configuration for `track` mode; for example, `bytetrack.yaml`. |
| `--device` | Automatic | `cpu`, `0` for the first CUDA GPU, etc. |
| `--output-dir` | `runs/autonomous_driving` | Output directory. |
| `--output-name` | `annotated_output.mp4` | Annotated video filename. |
| `--no-save` | Off | Disable saving video and CSV. |
| `--show` | Off | Display an OpenCV window. Press Q to stop. |
| `--all-classes` | Off | Disable the default COCO road-scene class filter. |
| `--train-data` | None | Train the selected task model using a dataset YAML, then exit. |
| `--epochs` | `100` | Number of training epochs. |
| `--batch` | `16` | Training batch size. |

View all options:

```bash
python autonomous_driving_yolo26.py --help
```

## 11. Troubleshooting

**`Could not open source`**

- Check that the video filename and path are correct.
- Try an absolute path.
- Check whether another application is using the webcam.
- Confirm that the RTSP/HTTP stream URL is reachable and that you have permission to access it.

**Model download or network error**

- Confirm that the computer has internet access on the first run.
- Try loading the relevant checkpoint separately with `from ultralytics import YOLO; YOLO("yolo26n.pt")`.
- Check that the installed Ultralytics package is current: `python -m pip install --upgrade ultralytics`.

**CUDA / GPU error**

- First test with `--device cpu`.
- Confirm that PyTorch detects your GPU and that the PyTorch build matches the installed CUDA environment.
- If GPU memory is insufficient, use a smaller model, lower `--imgsz`, or reduce the training `--batch` size.

**OpenCV window does not appear**

- Use `--show` only on a desktop session with GUI support.
- On headless servers, omit `--show` and inspect the saved video.

**No boxes appear**

- Check that the selected model is suitable for the task and dataset.
- Try a lower `--conf`, such as `0.15`.
- Use `--all-classes` when testing default COCO weights.
- Confirm that custom label IDs and names match the training YAML.

**Video output cannot be opened**

- Check that the video writer completed and the application exited cleanly.
- Try another media player. OpenCV writes the output using the `mp4v` codec, whose playback support can vary by system.

## 12. Limitations and safe use

- The project performs visual perception only. It does not implement vehicle localization, lane-level mapping, sensor fusion, motion forecasting, route planning, steering, throttle, or braking.
- A monocular depth map is a model estimate. Do not treat its values as a certified collision distance or a substitute for calibrated LiDAR/radar/stereo measurement.
- Tracking IDs can switch or disappear when objects are occluded, leave the frame, or look similar.
- Performance depends on camera placement, weather, lighting, image resolution, dataset coverage, model size, and hardware.
- Pretrained COCO weights do not automatically detect every road-specific category. Classes such as potholes, traffic cones, and ambulances generally require an appropriate custom dataset and trained checkpoint.
- Validate on representative footage and measure accuracy and latency before any real application.
- Check Ultralytics licensing and the licenses of datasets and model weights before commercial use.

## 13. Official documentation

- [Ultralytics YOLO26 models](https://docs.ultralytics.com/models/yolo26)
- [YOLO26 computer-vision tasks](https://docs.ultralytics.com/tasks)
- [Prediction mode](https://docs.ultralytics.com/modes/predict)
- [Tracking mode](https://docs.ultralytics.com/modes/track)
- [Training mode](https://docs.ultralytics.com/modes/train)
- [End-to-end / NMS-free detection](https://docs.ultralytics.com/guides/end2end-detection)

---

**Project:** `autonomous_driving_yolo26`  
**Purpose:** Educational road-scene perception with YOLO26.
