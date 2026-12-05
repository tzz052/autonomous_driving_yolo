"""
YOLO26 Autonomous-Driving Perception Demo
=========================================

A single-file learning project that can run these YOLO26 perception tasks:

    1. track      - Road-object detection + multi-object tracking (default)
    2. detect     - Object detection only
    3. segment    - Instance segmentation (one mask per detected object)
    4. semantic   - Semantic segmentation (one class per image pixel)
    5. depth      - Monocular depth estimation
    6. pose       - Human pose / keypoint estimation
    7. obb        - Oriented bounding-box detection
    8. fusion     - Instance segmentation + per-object depth estimates

IMPORTANT SCOPE:
- This is a computer-vision perception demo, NOT a complete autonomous-driving system.
- It does not steer, accelerate, brake, or control a real vehicle.
- Do not use it for real-world vehicle control or safety decisions.
- For real autonomous driving, combine validated perception with calibrated
  cameras, LiDAR/radar, localization, sensor fusion, prediction, planning,
  control, redundancy, and a safety-certified system.

Install:
    python -m pip install --upgrade ultralytics opencv-python numpy

Examples:
    python autonomous_driving_yolo26.py --source traffic.mp4 --task track --show
    python autonomous_driving_yolo26.py --source 0 --task track --show --nms-free
    python autonomous_driving_yolo26.py --source traffic.mp4 --task detect --show
    python autonomous_driving_yolo26.py --source traffic.mp4 --task segment --show
    python autonomous_driving_yolo26.py --source traffic.mp4 --task semantic --show
    python autonomous_driving_yolo26.py --source traffic.mp4 --task depth --show
    python autonomous_driving_yolo26.py --source traffic.mp4 --task pose --show
    python autonomous_driving_yolo26.py --source aerial_traffic.mp4 --task obb --show
    python autonomous_driving_yolo26.py --source traffic.mp4 --task fusion --show
    python autonomous_driving_yolo26.py --task detect --train-data road.yaml --epochs 100

The first run may download the selected pretrained YOLO26 checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from ultralytics import YOLO

# Used only for the depth task. This helper converts a floating-point depth map
# into a readable BGR colour image for display and video saving.
from ultralytics.utils.plotting import colorize_depth


# -----------------------------------------------------------------------------
# 1. Default model weights for every supported YOLO26 task
# -----------------------------------------------------------------------------
# "n" means Nano: the smallest model size and a sensible starting point for
# experimentation. For higher accuracy, test s/m/l/x, but benchmark on your
# own computer because larger models need more compute and memory.
DEFAULT_WEIGHTS = {
    "detect": "yolo26n.pt",
    "track": "yolo26n.pt",       # Tracking uses a detection model + tracker
    "segment": "yolo26n-seg.pt",
    "semantic": "yolo26n-sem.pt",
    "depth": "yolo26n-depth.pt",
    "pose": "yolo26n-pose.pt",
    "obb": "yolo26n-obb.pt",
    "fusion": "yolo26n-seg.pt",  # Fusion uses a segmentation model plus a depth model
}

# COCO class IDs for common road users and a few road-related objects.
# These IDs are appropriate for the standard COCO-pretrained detection,
# instance-segmentation and pose checkpoints. They are NOT universal IDs for
# custom datasets or the semantic/OBB checkpoints.
ROAD_COCO_CLASS_IDS = [
    0,   # person
    1,   # bicycle
    2,   # car
    3,   # motorcycle
    5,   # bus
    6,   # train
    7,   # truck
    9,   # traffic light
    11,  # stop sign
    12,  # parking meter
    14,  # bird
    15,  # cat
    16,  # dog
    17,  # horse
    18,  # sheep
    19,  # cow
    20,  # elephant
    21,  # bear
    22,  # zebra
    23,  # giraffe
]


def parse_source(source_text: str) -> int | str:
    """Convert a numeric camera source such as '0' into integer 0.

    OpenCV uses an integer for a local webcam (0 is usually the default
    camera). Video paths, image paths, and RTSP/HTTP stream URLs remain strings.
    """
    if source_text.isdigit():
        return int(source_text)
    return source_text


def choose_model(task: str, custom_weights: Optional[str]) -> str:
    """Choose an explicitly supplied checkpoint or the task's default one."""
    if custom_weights:
        return custom_weights
    return DEFAULT_WEIGHTS[task]


def get_device_kwargs(device: Optional[str]) -> dict[str, Any]:
    """Only pass a device argument when the user has specified one.

    Examples: --device cpu, --device 0, or --device 0,1.
    If omitted, Ultralytics chooses an available device automatically.
    """
    return {"device": device} if device else {}


def make_semantic_overlay(frame: np.ndarray, result: Any, alpha: float = 0.45) -> np.ndarray:
    """Blend a semantic class-ID map over the original frame.

    Semantic segmentation predicts a class for every pixel. It does not return
    one separate bounding box/mask per object. We map class IDs to colours and
    blend that colour map with the camera frame so road regions are easier to
    inspect visually.
    """
    if result.semantic_mask is None:
        return frame.copy()

    # Convert the model's tensor to a CPU NumPy array with shape (height,width).
    class_map = result.semantic_mask.data.cpu().numpy().astype(np.int32)

    # Make sure the class map has exactly the same dimensions as the frame.
    h, w = frame.shape[:2]
    if class_map.shape[:2] != (h, w):
        class_map = cv2.resize(
            class_map.astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.int32)

    # Generate a repeatable colour for each class ID. The fixed random seed
    # ensures that class 3 keeps the same colour in every video frame.
    max_class_id = max(int(class_map.max()), 0)
    rng = np.random.default_rng(26)
    palette = rng.integers(40, 256, size=(max_class_id + 1, 3), dtype=np.uint8)
    palette[0] = (0, 0, 0)  # Class 0 is shown as black in the overlay palette.
    colour_mask = palette[class_map]

    return cv2.addWeighted(frame, 1.0 - alpha, colour_mask, alpha, 0)


def render_result(frame: np.ndarray, result: Any, task: str) -> np.ndarray:
    """Create a displayable frame from the output of the selected task."""
    if task == "depth":
        # The depth model returns a floating-point map (H,W). YOLO26 depth
        # outputs are documented in metres, but real accuracy depends on the
        # camera/domain and may need calibration against measured distances.
        depth_map = result.depth.data.cpu().numpy()

        # Colourize depth for human viewing. Fixed range keeps the colour scale
        # stable between frames; tune vmax for the scene and camera.
        depth_colour = colorize_depth(
            depth_map,
            cmap="inferno",
            mode="metric",
            vmin=0.0,
            vmax=80.0,
        )

        # Place the RGB camera frame beside its predicted depth map.
        # Resize the depth visual only if needed to match the source frame.
        if depth_colour.shape[:2] != frame.shape[:2]:
            depth_colour = cv2.resize(
                depth_colour,
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        output = np.hstack((frame, depth_colour))
        cv2.putText(
            output,
            "YOLO26 monocular depth estimate (not a safety sensor)",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return output

    if task == "semantic":
        # A semantic mask assigns a class ID to each pixel. Blend it manually
        # instead of treating it like object-level boxes or instance masks.
        output = make_semantic_overlay(frame, result)
        cv2.putText(
            output,
            "Semantic segmentation: pixel-level scene classes",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return output

    # Ultralytics Results.plot() handles standard detection boxes, instance
    # masks, pose keypoints, and oriented boxes for their matching model type.
    return result.plot()


def render_fusion_result(
    frame: np.ndarray,
    segmentation_result: Any,
    depth_result: Any,
) -> np.ndarray:
    """Overlay a per-object median depth estimate on instance segmentation.

    We run two task-specific models on the same frame:
      1. YOLO26 instance segmentation identifies each road object and its mask.
      2. YOLO26 depth estimation predicts a dense depth map for the whole frame.

    For each object's mask, we take the median of valid depth pixels inside
    that mask. Median is less affected by stray/background pixels near mask
    boundaries than a simple mean. This value describes the visible surface
    region, not the object's exact centre or collision distance.
    """
    # First draw the segmentation masks, class labels and bounding boxes.
    output = segmentation_result.plot()

    if segmentation_result.boxes is None or segmentation_result.masks is None:
        return output

    # Depth map has one estimated depth value per source-image pixel.
    depth_map = depth_result.depth.data.cpu().numpy()

    for index, box in enumerate(segmentation_result.boxes):
        # Convert the predicted instance mask to a boolean NumPy array.
        mask = segmentation_result.masks.data[index].cpu().numpy() > 0.5

        # Keep the mask and depth map aligned. retina_masks=True normally gives
        # original-frame masks; this resize is a defensive fallback.
        if mask.shape != depth_map.shape:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (depth_map.shape[1], depth_map.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        # Remove zero, NaN and infinite depth values before taking the median.
        valid_pixels = mask & np.isfinite(depth_map) & (depth_map > 0)
        depth_values = depth_map[valid_pixels]

        if depth_values.size == 0:
            depth_label = "depth unavailable"
        else:
            median_depth_m = float(np.median(depth_values))
            depth_label = f"median depth ~ {median_depth_m:.1f} m"

        # Add a second line to the visual output near this object's box.
        class_id = int(box.cls[0].item())
        class_name = segmentation_result.names[class_id]
        x1, y1, _, _ = box.xyxy[0].cpu().numpy().astype(int).tolist()
        label_y = max(58, y1 - 8)  # keep text below the top status banner
        cv2.putText(
            output,
            f"{class_name}: {depth_label}",
            (max(5, x1), label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return output


def extract_detection_rows(result: Any, frame_number: int, elapsed_seconds: float) -> list[dict[str, Any]]:
    """Extract detection data for a CSV log.

    Each row stores the frame/time, class, confidence, bounding-box corners,
    and tracking ID (when tracking is enabled). The coordinates are pixel
    coordinates in the original frame.
    """
    rows: list[dict[str, Any]] = []

    # Segmentation, semantic segmentation and depth outputs do not necessarily
    # contain object boxes. Skip CSV box logging when boxes are unavailable.
    if result.boxes is None:
        return rows

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        if isinstance(result.names, dict):
            class_name = result.names.get(class_id, str(class_id))
        else:
            class_name = result.names[class_id] if class_id < len(result.names) else str(class_id)
        confidence = float(box.conf[0].item())
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()

        # box.id is populated by model.track(); it is None for plain detection.
        track_id = None
        if box.id is not None:
            track_id = int(box.id[0].item())

        rows.append({
            "frame": frame_number,
            "time_seconds": round(elapsed_seconds, 3),
            "track_id": track_id,
            "class_id": class_id,
            "class_name": class_name,
            "confidence": round(confidence, 5),
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2),
        })

    return rows


def add_status_text(frame: np.ndarray, task: str, fps: float, frame_number: int) -> np.ndarray:
    """Add simple status information to the displayed/saved frame."""
    output = frame.copy()
    label = f"YOLO26 | task={task} | frame={frame_number} | FPS={fps:.1f}"
    cv2.rectangle(output, (0, 0), (output.shape[1], 42), (20, 20, 20), -1)
    cv2.putText(
        output,
        label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    """Define command-line options so the same file can run every task."""
    parser = argparse.ArgumentParser(
        description="YOLO26 road-scene perception demo (not vehicle control)."
    )
    parser.add_argument(
        "--source",
        default="traffic.mp4",
        help="Video file, image file, webcam index (e.g. 0), or stream URL.",
    )
    parser.add_argument(
        "--task",
        choices=list(DEFAULT_WEIGHTS.keys()),
        default="track",
        help="Which YOLO26 perception task to run.",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional custom .pt checkpoint. Otherwise use the task's pretrained YOLO26n model.",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Inference size; defaults to 640 (768 for depth).")
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum detection confidence, from 0 to 1.")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold for the traditional NMS path.")
    parser.add_argument("--nms-free", action="store_true", help="Use YOLO26's one-to-one NMS-free head where supported.")
    parser.add_argument("--tracker", default="botsort.yaml", help="Tracker config for --task track (e.g. botsort.yaml or bytetrack.yaml).")
    parser.add_argument("--device", default=None, help="Inference device, e.g. cpu or 0 for first CUDA GPU.")
    parser.add_argument("--output-dir", default="runs/autonomous_driving", help="Folder for annotated video and CSV output.")
    parser.add_argument("--output-name", default="annotated_output.mp4", help="Output video filename.")
    parser.add_argument("--no-save", action="store_true", help="Do not save an annotated video or detection CSV.")
    parser.add_argument("--show", action="store_true", help="Display the annotated frames in an OpenCV window.")
    parser.add_argument("--all-classes", action="store_true", help="Do not filter COCO detection/track/segment/pose to common road classes.")
    parser.add_argument("--train-data", default=None, help="Optional dataset YAML: train this task-specific model and exit instead of running inference.")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs when --train-data is supplied.")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size when --train-data is supplied.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    # Basic argument validation prevents confusing model/config combinations.
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be between 0 and 1.")
    if not 0.0 <= args.iou <= 1.0:
        raise ValueError("--iou must be between 0 and 1.")
    if args.nms_free and args.task in {"semantic", "depth"}:
        raise ValueError(
            "--nms-free is for detection-style heads (detect, track, segment, pose, obb), "
            "not semantic segmentation or depth estimation."
        )

    # Choose a default inference size. YOLO26 depth checkpoints are released
    # at 768px; 640px is a common starting point for the other task variants.
    imgsz = args.imgsz if args.imgsz else (768 if args.task == "depth" else 640)

    # Load the correct task-specific model. Ultralytics downloads official
    # pretrained weights automatically the first time they are requested.
    weights = choose_model(args.task, args.weights)
    print(f"Loading model: {weights}")
    model = YOLO(weights)

    # Optional custom training mode. If --train-data is supplied, this script
    # trains the task-specific YOLO26 model and exits without opening a camera
    # or video. For --task track, the trainable checkpoint is a detector; the
    # tracker is used later only during inference.
    if args.train_data:
        print(f"Starting training with dataset YAML: {args.train_data}")
        model.train(
            data=args.train_data,
            epochs=args.epochs,
            imgsz=imgsz,
            batch=args.batch,
            project="runs/train",
            name=f"yolo26_{args.task}",
            **get_device_kwargs(args.device),
        )
        # Ultralytics stores the trainer's actual output directory here. The
        # best.pt checkpoint is written inside its weights/ subfolder.
        save_dir = Path(model.trainer.save_dir)
        print("Training finished.")
        print(f"Best checkpoint should be saved at: {save_dir / 'weights' / 'best.pt'}")
        return

    # Fusion mode needs a second, task-specific model. Segmentation supplies
    # object masks; depth estimation supplies the dense scene depth map.
    depth_model = None
    if args.task == "fusion":
        print("Loading auxiliary depth model: yolo26n-depth.pt")
        depth_model = YOLO("yolo26n-depth.pt")

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open source: {args.source}. Check the filename, webcam index, or stream URL."
        )

    # Read source properties. A fallback of 25 FPS is used when a webcam or
    # video file does not report a usable frame rate.
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 1:
        source_fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        # Some live cameras report dimensions only after their first frame.
        width, height = 0, 0

    # Increase imgsz if small distant objects are important and your hardware
    # can handle the extra computation (inference becomes slower and heavier).

    # Apply COCO road-user filtering only when using the default COCO-pretrained
    # weights. A custom checkpoint may use a completely different class order,
    # so custom weights default to all classes rather than using these COCO IDs.
    # Do not apply COCO IDs to semantic segmentation or DOTA-style OBB models.
    classes = None
    if not args.all_classes and args.weights is None and args.task in {"detect", "track", "segment", "fusion"}:
        classes = ROAD_COCO_CLASS_IDS
    elif not args.all_classes and args.weights is None and args.task == "pose":
        # The standard COCO pose checkpoint is a single-class person model.
        classes = [0]

    device_kwargs = get_device_kwargs(args.device)

    # nms=None selects the standard one-to-many prediction path, which performs
    # NMS. nms=False selects YOLO26's one-to-one end-to-end path where supported.
    # This is not a user-defined IoU threshold; --iou controls the traditional
    # NMS path, while --nms-free bypasses the IoU-based suppression stage.
    nms_value = False if args.nms_free else None

    output_dir = Path(args.output_dir)
    if not args.no_save:
        output_dir.mkdir(parents=True, exist_ok=True)

    video_writer = None
    csv_file = None
    csv_writer = None
    if not args.no_save:
        csv_path = output_dir / "detections.csv"
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_fields = [
            "frame", "time_seconds", "track_id", "class_id", "class_name",
            "confidence", "x1", "y1", "x2", "y2",
        ]
        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        csv_writer.writeheader()
        print(f"CSV detections will be written to: {csv_path}")

    frame_number = 0
    start_time = time.perf_counter()

    print("\nStarting inference...")
    print("Press Q in the display window to stop. Press Ctrl+C in the terminal to interrupt.\n")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("End of video/source reached.")
                break

            frame_number += 1
            frame_start = time.perf_counter()

            # -----------------------------------------------------------------
            # 2. Run the selected YOLO26 task
            # -----------------------------------------------------------------
            common_predict_args: dict[str, Any] = {
                "imgsz": imgsz,
                "verbose": False,
                **device_kwargs,
            }

            if args.task in {"detect", "track", "segment", "pose", "obb", "fusion"}:
                # These tasks have detection-style outputs, so confidence
                # threshold and optional NMS-free head selection are relevant.
                common_predict_args.update({
                    "conf": args.conf,
                    "iou": args.iou,
                    "nms": nms_value,
                })
                if args.task != "obb" and classes is not None:
                    common_predict_args["classes"] = classes
                if args.task == "fusion":
                    # Full-resolution instance masks are important because we
                    # will sample depth values at the mask's pixel positions.
                    common_predict_args["retina_masks"] = True

            if args.task == "track":
                # persist=True tells the tracker that each frame follows the
                # previous frame from the same video stream. Do not reuse this
                # model tracker state for unrelated videos/camera streams.
                results = model.track(
                    frame,
                    persist=True,
                    tracker=args.tracker,
                    **common_predict_args,
                )
            elif args.task == "fusion":
                # Run instance segmentation on the current frame.
                segmentation_results = model.predict(frame, **common_predict_args)
                result = segmentation_results[0]

                # Run depth estimation on the same frame. Depth models use
                # their own recommended input size (768 for released weights).
                depth_results = depth_model.predict(
                    frame,
                    imgsz=768,
                    verbose=False,
                    **device_kwargs,
                )
                depth_result = depth_results[0]
            else:
                # For depth and semantic segmentation, outputs are dense pixel
                # maps rather than object boxes, so conf/NMS are not added.
                # For segment/pose/OBB/detect, suitable prediction args are
                # passed above.
                results = model.predict(frame, **common_predict_args)
                result = results[0]

            # -----------------------------------------------------------------
            # 3. Render task-specific output
            # -----------------------------------------------------------------
            if args.task == "fusion":
                annotated = render_fusion_result(frame, result, depth_result)
            else:
                annotated = render_result(frame, result, args.task)

            # Record object detections/track IDs for tasks that produce boxes.
            if csv_writer is not None:
                elapsed_seconds = frame_number / source_fps
                for row in extract_detection_rows(result, frame_number, elapsed_seconds):
                    csv_writer.writerow(row)

            # Estimate end-to-end loop FPS. This includes model inference,
            # post-processing and rendering; it is not a benchmark measurement.
            processing_time = max(time.perf_counter() - frame_start, 1e-9)
            loop_fps = 1.0 / processing_time
            final_frame = add_status_text(annotated, args.task, loop_fps, frame_number)

            # Create the output video writer only after the final frame size is
            # known. Depth mode places the original and depth visualization
            # side by side, so its output video is twice the input width.
            if not args.no_save and video_writer is None:
                out_h, out_w = final_frame.shape[:2]
                output_path = output_dir / args.output_name
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(
                    str(output_path), fourcc, source_fps, (out_w, out_h)
                )
                if not video_writer.isOpened():
                    raise RuntimeError(f"Could not create output video: {output_path}")
                print(f"Annotated video will be written to: {output_path}")

            if video_writer is not None:
                video_writer.write(final_frame)

            if args.show:
                cv2.imshow("YOLO26 Autonomous Driving Perception", final_frame)
                # Wait 1 ms per frame; Q lets the user close the demo cleanly.
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped by user.")
                    break

            if frame_number % 30 == 0:
                total_elapsed = max(time.perf_counter() - start_time, 1e-9)
                average_fps = frame_number / total_elapsed
                print(
                    f"Processed {frame_number} frames | "
                    f"current loop FPS: {loop_fps:.2f} | "
                    f"average FPS: {average_fps:.2f}"
                )

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        # Always release camera/video handles and close windows/files, even if
        # an error occurs or the user interrupts the program.
        cap.release()
        if video_writer is not None:
            video_writer.release()
        if csv_file is not None:
            csv_file.close()
        cv2.destroyAllWindows()

    print("\nFinished.")
    if not args.no_save:
        print(f"Output folder: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
