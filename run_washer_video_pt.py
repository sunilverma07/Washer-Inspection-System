#!/usr/bin/env python3
"""Run a YOLO .pt detector on a video, optionally displaying/saving the result."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO
from washer_inspection import draw_box_outline, draw_inspection, draw_label_background, inspect_washers


RED = (0, 0, 255)
GREEN = (0, 200, 0)
BLUE = (255, 140, 0)
WHITE = (255, 255, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect washer classes in a video using a YOLO PyTorch .pt model."
    )
    parser.add_argument("--video", required=True, type=Path, help="Input video path")
    parser.add_argument("--model", required=True, type=Path, help="YOLO .pt weights")
    parser.add_argument(
        "--output", type=Path, help="Optional output video (.mp4 or .avi); omit to skip saving"
    )
    parser.add_argument("--show", action="store_true", help="Display frames while processing (q/Esc exits)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold (default: 0.50)")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold (default: 0.50)")
    parser.add_argument("--device", help="Optional Ultralytics device, e.g. cpu, 0, or 0,1")
    parser.add_argument("--line-width", type=int, default=3, help="Bounding-box line width")
    return parser.parse_args()


def class_name(names: dict, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def style_for(name: str, confidence: float) -> tuple[str, tuple[int, int, int]]:
    normalized = name.casefold().replace("-", "_").replace(" ", "_")
    if normalized in {"pass", "passed", "okay", "ok"}:
        return f"OKAY  {confidence:.2f}", GREEN
    if normalized in {"failed", "fail", "failure"}:
        return f"NG  {confidence:.2f}", RED
    if "ng_washer" in normalized or normalized in {"ngwasher", "ng"}:
        return f"{name}  {confidence:.2f}", RED
    if "washer" in normalized:
        return f"{name}  {confidence:.2f}", BLUE
    return f"{name}  {confidence:.2f}", BLUE


def draw_box(
    frame, coordinates, label: str, color: tuple[int, int, int], line_width: int
) -> None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in coordinates]
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width - 1, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return

    draw_box_outline(frame, (x1, y1, x2, y2), color, line_width)
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = max(0.55, min(0.9, width / 1600.0))
    text_thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, scale, text_thickness
    )
    pad = 4
    left = max(0, min(width - text_width - pad * 2, x1))
    top = y1 - text_height - baseline - pad
    if top < 0:
        top = min(height - text_height - baseline - pad, y1 + line_width)
    origin = (left + pad, min(height - 1, top + text_height + pad))
    draw_label_background(frame, left, top, left + text_width + 2 * pad,
                          top + text_height + baseline + pad)
    cv2.putText(frame, label, origin, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, label, origin, font, scale, color, text_thickness, cv2.LINE_AA)


def make_writer(output_path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    suffix = output_path.suffix.casefold()
    codecs = {".mp4": "mp4v", ".avi": "XVID"}
    if suffix not in codecs:
        raise ValueError("Output video extension must be .mp4 or .avi")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*codecs[suffix]), fps, size
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")
    return writer


def ensure_display_available() -> None:
    """Fail before inference when this OpenCV build has no GUI backend."""
    window = "Washer detector (.pt)"
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    except cv2.error as exc:
        raise RuntimeError(
            "Live display was requested, but this OpenCV build has no GUI support. "
            "Use the script without --show to process/save headlessly, or install a "
            "GUI-enabled OpenCV build in this environment."
        ) from exc
    finally:
        safe_destroy_windows()


def safe_destroy_windows() -> None:
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        # Headless OpenCV builds do not implement HighGUI cleanup either.
        pass


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"Error: input video does not exist: {args.video}", file=sys.stderr)
        return 2
    if not args.model.is_file():
        print(f"Error: model file does not exist: {args.model}", file=sys.stderr)
        return 2
    if args.model.suffix.casefold() != ".pt":
        print("Error: --model must point to a .pt file", file=sys.stderr)
        return 2
    if args.output and args.output.resolve() == args.video.resolve():
        print("Error: output path must not overwrite the input video", file=sys.stderr)
        return 2
    if args.imgsz <= 0 or not 0.0 <= args.conf <= 1.0 or not 0.0 <= args.iou <= 1.0:
        print("Error: imgsz must be positive and conf/iou must be in [0, 1]", file=sys.stderr)
        return 2

    capture = None
    writer = None
    try:
        if args.show:
            ensure_display_available()
        model = YOLO(str(args.model), task="detect")
        capture = cv2.VideoCapture(str(args.video))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open input video: {args.video}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError("Could not read valid video dimensions")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.output:
            writer = make_writer(args.output, fps, (width, height))

        frame_index = 0
        window = "Washer detector (.pt)"
        if args.show:
            # WINDOW_NORMAL enables resize/maximize; KEEPRATIO avoids stretching frames.
            cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(window, min(width, 1280), min(height, 800))
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            predict_args = {
                "source": frame,
                "imgsz": args.imgsz,
                "conf": args.conf,
                "iou": args.iou,
                # Compare boxes across classes so duplicate labels for one object
                # compete; Ultralytics keeps the highest-confidence detection.
                "agnostic_nms": True,
                "verbose": False,
                "stream": False,
            }
            if args.device is not None:
                predict_args["device"] = args.device
            result = model.predict(**predict_args)[0]

            detections = []
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                scores = result.boxes.conf.cpu().numpy()
                for box, class_id, score in zip(boxes, classes, scores):
                    name = class_name(model.names, int(class_id))
                    detections.append((box, name, float(score)))

            report = inspect_washers(detections, frame.shape[1])
            draw_inspection(frame, report, draw_box, args.line_width)

            if writer is not None:
                writer.write(frame)
            if args.show:
                try:
                    cv2.imshow(window, frame)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as exc:
                    raise RuntimeError(
                        "OpenCV could not display a frame. Run without --show or "
                        "install a GUI-enabled OpenCV build."
                    ) from exc
                if key in (ord("q"), 27):
                    print("Stopped by user.")
                    break

            frame_index += 1
            if frame_index % 100 == 0:
                suffix = f"/{total_frames}" if total_frames > 0 else ""
                print(f"Processed {frame_index}{suffix} frames")

        print(f"Processed {frame_index} frames from {args.video}")
        if args.output:
            print(f"Saved annotated video to {args.output}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            safe_destroy_windows()


if __name__ == "__main__":
    raise SystemExit(main())
