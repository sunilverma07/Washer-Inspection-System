
#!/usr/bin/env python3
"""Run a YOLO washer detector on a live camera feed."""

from __future__ import annotations

import argparse
import sys
import time
import threading
from pathlib import Path

import cv2
from ultralytics import YOLO

from washer_inspection import (
    draw_box_outline,
    draw_inspection,
    draw_label_background,
    inspect_washers,
)

from plc import PLC


try:
    from camera import Camera as ProjectCamera
except ImportError:
    ProjectCamera = None


# ============================================================
# COLORS
# ============================================================

RED = (0, 0, 255)
GREEN = (0, 200, 0)
BLUE = (255, 140, 0)
WHITE = (255, 255, 255)


WINDOW_NAME = "Washer Camera Inspection"


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Run a YOLO washer detector on a live camera."
    )

    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Model file (.pt or .onnx)"
    )

    parser.add_argument(
        "--backend",
        choices=("auto", "project", "opencv"),
        default="auto",
        help="Camera source"
    )

    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera index"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference size"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.50,
        help="Confidence threshold"
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.50,
        help="NMS IoU threshold"
    )

    parser.add_argument(
        "--device",
        help="Optional device, e.g. cpu or 0"
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output video"
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Output video FPS"
    )

    parser.add_argument(
        "--width",
        type=int,
        help="Requested camera width"
    )

    parser.add_argument(
        "--height",
        type=int,
        help="Requested camera height"
    )

    parser.add_argument(
        "--line-width",
        type=int,
        default=3,
        help="Bounding-box line width"
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Disable live viewer"
    )

    return parser.parse_args()


# ============================================================
# CLASS NAME
# ============================================================

def get_class_name(names, class_id: int) -> str:

    if isinstance(names, dict):
        return str(names.get(class_id, class_id))

    return (
        str(names[class_id])
        if 0 <= class_id < len(names)
        else str(class_id)
    )


# ============================================================
# LABEL STYLE
# ============================================================

def style_for(
    name: str,
    confidence: float
) -> tuple[str, tuple[int, int, int]]:

    normalized = (
        name.casefold()
        .replace("-", "_")
        .replace(" ", "_")
    )

    if normalized in {
        "pass",
        "passed",
        "okay",
        "ok"
    }:
        return f"OKAY  {confidence:.2f}", GREEN

    if normalized in {
        "failed",
        "fail",
        "failure"
    }:
        return f"NG  {confidence:.2f}", RED

    if (
        "ng_washer" in normalized
        or normalized in {"ngwasher", "ng"}
    ):
        return f"{name}  {confidence:.2f}", RED

    if "washer" in normalized:
        return f"{name}  {confidence:.2f}", BLUE

    return f"{name}  {confidence:.2f}", BLUE


# ============================================================
# DRAW BOX
# ============================================================

def draw_box(
    frame,
    coordinates,
    label: str,
    color,
    line_width: int
) -> None:

    frame_h, frame_w = frame.shape[:2]

    x1, y1, x2, y2 = [
        int(round(float(value)))
        for value in coordinates
    ]

    x1 = max(0, min(frame_w - 1, x1))
    x2 = max(0, min(frame_w - 1, x2))

    y1 = max(0, min(frame_h - 1, y1))
    y2 = max(0, min(frame_h - 1, y2))

    if x2 <= x1 or y2 <= y1:
        return

    draw_box_outline(
        frame,
        (x1, y1, x2, y2),
        color,
        line_width
    )

    font = cv2.FONT_HERSHEY_DUPLEX

    scale = max(
        0.55,
        min(0.9, frame_w / 1600.0)
    )

    thickness = 2

    (text_w, text_h), baseline = cv2.getTextSize(
        label,
        font,
        scale,
        thickness
    )

    pad = 4

    left = max(
        0,
        min(
            frame_w - text_w - 2 * pad,
            x1
        )
    )

    top = y1 - text_h - baseline - pad

    if top < 0:

        top = min(
            frame_h - text_h - baseline - pad,
            y1 + line_width
        )

    origin = (
        left + pad,
        min(
            frame_h - 1,
            top + text_h + pad
        )
    )

    draw_label_background(
        frame,
        left,
        top,
        left + text_w + 2 * pad,
        top + text_h + baseline + pad
    )

    cv2.putText(
        frame,
        label,
        origin,
        font,
        scale,
        (0, 0, 0),
        4,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        label,
        origin,
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


# ============================================================
# LATEST FRAME CAMERA
# ============================================================

class CameraSource:
    """
    Camera adapter.

    A background thread continuously reads the camera.
    Only the newest frame is kept.

    This prevents old camera frames from building up while
    YOLO is processing.
    """

    def __init__(self, args: argparse.Namespace):

        use_project = (
            args.backend == "project"
            or (
                args.backend == "auto"
                and ProjectCamera is not None
            )
        )

        if (
            args.backend == "project"
            and ProjectCamera is None
        ):
            raise RuntimeError(
                "The project camera backend was requested, "
                "but camera.py could not be imported."
            )

        self.project_camera = use_project

        if use_project:

            self.source = ProjectCamera()

            if not self.source.open():

                raise RuntimeError(
                    "Camera.open() failed"
                )

        else:

            self.source = cv2.VideoCapture(
                args.camera_index
            )

            if not self.source.isOpened():

                raise RuntimeError(
                    f"Could not open OpenCV camera "
                    f"index {args.camera_index}"
                )

            if args.width:

                self.source.set(
                    cv2.CAP_PROP_FRAME_WIDTH,
                    args.width
                )

            if args.height:

                self.source.set(
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    args.height
                )

        self.latest_frame = None

        self.lock = threading.Lock()

        self.running = False

        self.thread = None

        self.frame_counter = 0

    # --------------------------------------------------------
    # START CAMERA THREAD
    # --------------------------------------------------------

    def start(self):

        if self.running:
            return

        self.running = True

        self.thread = threading.Thread(
            target=self._reader_loop,
            daemon=True
        )

        self.thread.start()

    # --------------------------------------------------------
    # CAMERA READER THREAD
    # --------------------------------------------------------

    def _reader_loop(self):

        while self.running:

            try:

                if self.project_camera:

                    frame = self.source.read()

                else:

                    ok, frame = self.source.read()

                    if not ok:
                        frame = None

                if frame is not None:

                    with self.lock:

                        self.latest_frame = frame

                        self.frame_counter += 1

                else:

                    time.sleep(0.001)

            except Exception:

                time.sleep(0.001)

    # --------------------------------------------------------
    # GET LATEST FRAME
    # --------------------------------------------------------

    def read(self):

        with self.lock:

            if self.latest_frame is None:

                return None

            return self.latest_frame.copy()

    # --------------------------------------------------------
    # RELEASE
    # --------------------------------------------------------

    def release(self):

        self.running = False

        if self.thread is not None:

            self.thread.join(
                timeout=1.0
            )

        try:

            self.source.release()

        except Exception:

            pass


# ============================================================
# VIDEO WRITER
# ============================================================

def make_writer(
    path: Path,
    fps: float,
    frame_size: tuple[int, int]
) -> cv2.VideoWriter:

    suffix = path.suffix.casefold()

    codec = {
        ".mp4": "mp4v",
        ".avi": "XVID"
    }.get(suffix)

    if codec is None:

        raise ValueError(
            "Output video extension must be .mp4 or .avi"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*codec),
        fps,
        frame_size
    )

    if not writer.isOpened():

        raise RuntimeError(
            f"Could not create output video: {path}"
        )

    return writer


# ============================================================
# SAFE WINDOWS
# ============================================================

def safe_destroy_windows():

    try:

        cv2.destroyAllWindows()

    except cv2.error:

        pass


# ============================================================
# DISPLAY CHECK
# ============================================================

def ensure_display_available():

    try:

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
            | cv2.WINDOW_KEEPRATIO
        )

    except cv2.error as exc:

        raise RuntimeError(
            "Live display is unavailable in this OpenCV build."
        ) from exc

    finally:

        safe_destroy_windows()


# ============================================================
# MAIN
# ============================================================

def main() -> int:

    args = parse_args()

    # ========================================================
    # VALIDATION
    # ========================================================

    if not args.model.is_file():

        print(
            f"Error: model file not found: {args.model}",
            file=sys.stderr
        )

        return 2

    if args.model.suffix.casefold() not in {
        ".pt",
        ".onnx"
    }:

        print(
            "Error: --model must be .pt or .onnx",
            file=sys.stderr
        )

        return 2

    if (
        args.imgsz <= 0
        or not 0 <= args.conf <= 1
        or not 0 <= args.iou <= 1
    ):

        print(
            "Error: imgsz must be positive "
            "and conf/iou must be in [0,1]",
            file=sys.stderr
        )

        return 2

    if (
        args.output
        and args.output.suffix.casefold()
        not in {".mp4", ".avi"}
    ):

        print(
            "Error: output video must be .mp4 or .avi",
            file=sys.stderr
        )

        return 2

    # ========================================================
    # VARIABLES
    # ========================================================

    camera = None
    writer = None
    plc = None

    show = not args.no_show

    try:

        # ====================================================
        # DISPLAY
        # ====================================================

        if show:

            ensure_display_available()

        # ====================================================
        # LOAD YOLO
        # ====================================================

        print()
        print("Loading YOLO model...")

        model = YOLO(
            str(args.model),
            task="detect"
        )

        print(
            f"Model loaded: {args.model}"
        )

        # ====================================================
        # OPEN CAMERA
        # ====================================================

        print()
        print("Opening camera...")

        camera = CameraSource(args)

        camera.start()

        # Wait for first frame

        first_frame = None

        start_wait = time.monotonic()

        while first_frame is None:

            first_frame = camera.read()

            if (
                time.monotonic()
                - start_wait
                > 5.0
            ):

                raise RuntimeError(
                    "Camera opened, but did not provide a frame"
                )

            time.sleep(0.001)

        if (
            first_frame.ndim != 3
            or first_frame.shape[2] != 3
        ):

            raise RuntimeError(
                "Camera returned a frame "
                "that is not a 3-channel image"
            )

        frame_h, frame_w = first_frame.shape[:2]

        print(
            f"Camera resolution: "
            f"{frame_w} x {frame_h}"
        )

        # ====================================================
        # CONNECT PLC
        # ====================================================

        print()
        print("Connecting to PLC...")

        plc = PLC()

        if not plc.connect():

            print(
                "PLC connection failed."
            )

            return 1

        print(
            "PLC ready: "
            "D101=LEFT | D102=CENTER | D103=RIGHT"
        )

        # ====================================================
        # OUTPUT VIDEO
        # ====================================================

        if args.output:

            writer = make_writer(
                args.output,
                args.fps,
                (frame_w, frame_h)
            )

        # ====================================================
        # DISPLAY
        # ====================================================

        if show:

            cv2.namedWindow(
                WINDOW_NAME,
                cv2.WINDOW_NORMAL
                | cv2.WINDOW_KEEPRATIO
            )

            cv2.resizeWindow(
                WINDOW_NAME,
                min(frame_w, 1280),
                min(frame_h, 800)
            )

        # ====================================================
        # YOLO DEVICE OPTIMIZATION
        # ====================================================

        predict_extra = {}

        if args.device is not None:

            predict_extra["device"] = args.device

        # ====================================================
        # MAIN LOOP
        # ====================================================

        last_plc_result = None

        processed_frames = 0

        last_print = time.monotonic()

        fps_value = 0.0

        # ----------------------------------------------------
        # IMPORTANT:
        # We keep the latest frame only.
        # ----------------------------------------------------

        while True:

            # =================================================
            # GET LATEST CAMERA FRAME
            # =================================================

            frame_start = time.perf_counter()

            frame = camera.read()

            if frame is None:

                time.sleep(0.001)

                continue

            # =================================================
            # YOLO
            # =================================================

            yolo_start = time.perf_counter()

            inference_args = {

                "source": frame,

                "imgsz": args.imgsz,

                "conf": args.conf,

                "iou": args.iou,

                "agnostic_nms": True,

                "verbose": False,

            }

            inference_args.update(
                predict_extra
            )

            result = model.predict(
                **inference_args
            )[0]

            yolo_time = (
                time.perf_counter()
                - yolo_start
            )

            # =================================================
            # DISPLAY IMAGE
            # =================================================

            display = frame.copy()

            # =================================================
            # GET DETECTIONS
            # =================================================

            detections = []

            if result.boxes is not None:

                boxes = (
                    result.boxes.xyxy
                    .cpu()
                    .numpy()
                )

                class_ids = (
                    result.boxes.cls
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                scores = (
                    result.boxes.conf
                    .cpu()
                    .numpy()
                )

                for (
                    box,
                    class_id,
                    score
                ) in zip(
                    boxes,
                    class_ids,
                    scores
                ):

                    name = get_class_name(
                        model.names,
                        int(class_id)
                    )

                    detections.append(
                        (
                            box,
                            name,
                            float(score)
                        )
                    )

            # =================================================
            # INSPECTION
            # =================================================

            inspection_start = time.perf_counter()

            report = inspect_washers(
                detections,
                display.shape[1]
            )

            draw_inspection(
                display,
                report,
                draw_box,
                args.line_width
            )

            inspection_time = (
                time.perf_counter()
                - inspection_start
            )

            # =================================================
            # STATION RESULTS
            # =================================================

            left_ok = (
                report["stations"]["left"]["status"]
                == "OKAY"
            )

            center_ok = (
                report["stations"]["center"]["status"]
                == "OKAY"
            )

            right_ok = (
                report["stations"]["right"]["status"]
                == "OKAY"
            )

            plc_result = (
                left_ok,
                center_ok,
                right_ok
            )

            # =================================================
            # PLC WRITE
            # =================================================

            plc_time = 0.0

            if plc_result != last_plc_result:

                plc_start = time.perf_counter()

                print()
                print(
                    "Inspection Result -> "
                    f"LEFT={'OK' if left_ok else 'NG'} | "
                    f"CENTER={'OK' if center_ok else 'NG'} | "
                    f"RIGHT={'OK' if right_ok else 'NG'}"
                )

                plc.write_inspection_result(
                    left=left_ok,
                    center=center_ok,
                    right=right_ok
                )

                plc_time = (
                    time.perf_counter()
                    - plc_start
                )

                last_plc_result = plc_result

                print(
                    f"Timing -> "
                    f"YOLO: {yolo_time * 1000:.0f} ms | "
                    f"Inspection: {inspection_time * 1000:.0f} ms | "
                    f"PLC: {plc_time * 1000:.0f} ms"
                )

            # =================================================
            # TOTAL PROCESSING TIME
            # =================================================

            total_time = (
                time.perf_counter()
                - frame_start
            )

            current_fps = (
                1.0 / total_time
                if total_time > 0
                else 0.0
            )

            if fps_value == 0:

                fps_value = current_fps

            else:

                fps_value = (
                    0.85 * fps_value
                    + 0.15 * current_fps
                )

            # =================================================
            # DISPLAY INFORMATION
            # =================================================

            cv2.putText(
                display,
                (
                    f"FPS: {fps_value:.1f}   "
                    f"YOLO: {yolo_time * 1000:.0f}ms"
                ),
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                WHITE,
                2,
                cv2.LINE_AA
            )

            # =================================================
            # SAVE VIDEO
            # =================================================

            if writer is not None:

                writer.write(display)

            # =================================================
            # SHOW
            # =================================================

            if show:

                cv2.imshow(
                    WINDOW_NAME,
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (
                    ord("q"),
                    27
                ):

                    break

            # =================================================
            # FRAME COUNT
            # =================================================

            processed_frames += 1

            if (
                time.monotonic()
                - last_print
                >= 5.0
            ):

                print(
                    f"Processed frames: "
                    f"{processed_frames} | "
                    f"FPS: {fps_value:.1f} | "
                    f"YOLO: {yolo_time * 1000:.0f} ms"
                )

                last_print = time.monotonic()

        # ====================================================
        # FINISHED
        # ====================================================

        print()
        print(
            f"Processed {processed_frames} frames."
        )

        if args.output:

            print(
                f"Saved video: {args.output}"
            )

        return 0

    # ========================================================
    # INTERRUPT
    # ========================================================

    except KeyboardInterrupt:

        print(
            "Interrupted by user."
        )

        return 0

    # ========================================================
    # ERROR
    # ========================================================

    except Exception as exc:

        print(
            f"Error: {exc}",
            file=sys.stderr
        )

        return 1

    # ========================================================
    # CLEANUP
    # ========================================================

    finally:

        if camera is not None:

            camera.release()

        if writer is not None:

            writer.release()

        if plc is not None:

            plc.disconnect()

        if show:

            safe_destroy_windows()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    raise SystemExit(
        main()
    )

