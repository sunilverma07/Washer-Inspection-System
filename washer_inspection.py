"""Shared per-station (left/center/right) washer inspection logic."""

from __future__ import annotations

from typing import Callable

import cv2

from washer_height_config import (
    STATIONS,
    WASHER_POSITIONS,
    X_SPLIT_FRACTIONS,
    WASHER_HEIGHT_LIMITS_PX,
    SHOW_HEIGHT_PX,
    SHOW_CONFIDENCE,
    BOUNDING_BOX_STYLE,
    CORNER_LENGTH_RATIO,
    LABEL_BACKGROUND_ALPHA,
)


RED = (0, 0, 255)
GREEN = (0, 200, 0)
BLUE = (255, 140, 0)
WHITE = (255, 255, 255)


def draw_box_outline(frame, coordinates, color, line_width: int = 3) -> None:
    """Draw either a full rectangle or a restrained four-corner outline."""
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in coordinates]
    x1, x2 = max(0, min(frame_w - 1, x1)), max(0, min(frame_w - 1, x2))
    y1, y2 = max(0, min(frame_h - 1, y1)), max(0, min(frame_h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return
    if BOUNDING_BOX_STYLE.casefold() != "corners":
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_width, cv2.LINE_AA)
        return

    corner = max(8, min(int(min(x2 - x1, y2 - y1) * CORNER_LENGTH_RATIO), 36))
    for sx, sy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
        ex = sx + corner if sx == x1 else sx - corner
        ey = sy + corner if sy == y1 else sy - corner
        cv2.line(frame, (sx, sy), (ex, sy), color, line_width, cv2.LINE_AA)
        cv2.line(frame, (sx, sy), (sx, ey), color, line_width, cv2.LINE_AA)


def draw_label_background(frame, left: int, top: int, right: int, bottom: int) -> None:
    """Add a subtle translucent white backing under overlay text."""
    frame_h, frame_w = frame.shape[:2]
    left, right = max(0, left), min(frame_w, right)
    top, bottom = max(0, top), min(frame_h, bottom)
    if right <= left or bottom <= top or LABEL_BACKGROUND_ALPHA <= 0:
        return
    roi = frame[top:bottom, left:right]
    white = roi.copy()
    white[:] = (255, 255, 255)
    cv2.addWeighted(white, LABEL_BACKGROUND_ALPHA, roi,
                    1.0 - LABEL_BACKGROUND_ALPHA, 0, roi)


def _normalize_class(name: str) -> str:
    return name.casefold().replace("-", "_").replace(" ", "_")


def _station_for_x(x: float, frame_width: int) -> str:
    fraction = x / max(frame_width, 1)
    if fraction < X_SPLIT_FRACTIONS[0]:
        return "left"
    if fraction < X_SPLIT_FRACTIONS[1]:
        return "center"
    return "right"


def _height_failure(station: str, position: str, height_px: int) -> str | None:
    limits = WASHER_HEIGHT_LIMITS_PX[station][position]
    minimum, maximum = limits["min"], limits["max"]
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(f"Invalid height limits for {station}/{position}: min exceeds max")
    if minimum is not None and height_px < minimum:
        return f"{position} washer is short ({height_px}px < {minimum}px)"
    if maximum is not None and height_px > maximum:
        return f"{position} washer is tall ({height_px}px > {maximum}px)"
    return None


def inspect_washers(detections, frame_width: int) -> dict:
    """Evaluate each holder independently.

    Detection format: (xyxy, class_name, confidence). Stations are separated
    by x position. Inside each station, washer boxes are sorted from bottom to
    top and assigned bottom/middle/top in that order; no fixed y-coordinate
    bands are used, so a lone detection maps to the bottom position.
    """
    stations = {
        station: {
            "candidates": [],
            "model_failed": False,
            "model_pass": False,
            "status_anchor_boxes": [],
        }
        for station in STATIONS
    }

    for box, name, confidence in detections:
        normalized = _normalize_class(str(name))
        x1, y1, x2, y2 = map(float, box)
        station = _station_for_x((x1 + x2) / 2.0, frame_width)

        if normalized in {"failed", "fail", "failure"}:
            stations[station]["model_failed"] = True
            stations[station]["status_anchor_boxes"].append((x1, y1, x2, y2))
            continue
        if normalized in {"pass", "passed", "okay", "ok"}:
            stations[station]["model_pass"] = True
            stations[station]["status_anchor_boxes"].append((x1, y1, x2, y2))
            continue
        if normalized not in {"washer", "ng_washer", "ngwasher", "ng"}:
            continue

        candidate = {
            "box": (x1, y1, x2, y2),
            "class_name": str(name),
            "normalized_class": normalized,
            "confidence": float(confidence),
            "y_center": (y1 + y2) / 2.0,
        }
        stations[station]["candidates"].append(candidate)

    reports = {}
    for station in STATIONS:
        station_data = stations[station]
        candidates = station_data["candidates"]
        # YOLO NMS already removes overlapping duplicates. If extra non-overlap
        # boxes remain, use the three most confident predictions. Fill physical
        # positions from the bottom upward: one -> bottom, two -> bottom/middle,
        # three -> bottom/middle/top.
        if len(candidates) > len(WASHER_POSITIONS):
            candidates = sorted(
                candidates, key=lambda item: item["confidence"], reverse=True
            )[: len(WASHER_POSITIONS)]
        candidates = sorted(candidates, key=lambda item: item["y_center"], reverse=True)
        selected = {position: None for position in WASHER_POSITIONS}
        fill_order = tuple(reversed(WASHER_POSITIONS))
        for position, item in zip(fill_order, candidates):
            selected[position] = item

        missing_count = max(0, len(WASHER_POSITIONS) - len(station_data["candidates"]))
        all_washers = len(candidates) == len(WASHER_POSITIONS) and all(
            item["normalized_class"] == "washer" for item in candidates
        )
        ng_positions = [
            position
            for position, item in selected.items()
            if item is not None
            and item["normalized_class"] in {"ng_washer", "ngwasher", "ng"}
        ]

        height_failures = []
        unconfigured = []
        for position, item in selected.items():
            if item is None:
                continue
            item["height_px"] = max(0, int(round(item["box"][3] - item["box"][1])))
            item["height_failure"] = None
            if all_washers:
                limits = WASHER_HEIGHT_LIMITS_PX[station][position]
                if limits["min"] is None and limits["max"] is None:
                    unconfigured.append(position)
                item["height_failure"] = _height_failure(
                    station, position, item["height_px"]
                )
                if item["height_failure"]:
                    height_failures.append(item["height_failure"])

        model_failed = station_data["model_failed"]
        model_pass = station_data["model_pass"]
        reasons = []
        if missing_count:
            found = len(station_data["candidates"])
            reasons.append(f"Detected {found}/{len(WASHER_POSITIONS)} washer boxes")
        if ng_positions:
            reasons.append("NG_washer: " + ", ".join(ng_positions))
        if model_failed:
            reasons.append("Model detected FAILED")
        if model_pass:
            reasons.append("Model detected PASS")
        reasons.extend(height_failures)

        # A FAILED class remains NG unless this station has all three plain
        # Washer detections and configured height limits pass for every row.
        failed_override_has_limits = model_failed and all_washers and not unconfigured
        if missing_count or not all_washers or ng_positions:
            status = "NG"
        elif height_failures:
            status = "NG"
        elif model_failed and not failed_override_has_limits:
            status = "NG"
            reasons.append("Configure limits for all three rows to apply the height override")
        else:
            status = "OKAY"
            if model_failed:
                reasons.append("All three heights pass; height rule overrides FAILED")
            elif model_pass:
                reasons.append("Model PASS; all three washer positions and heights pass")
            elif unconfigured:
                reasons.append("Height limits not set for: " + ", ".join(unconfigured))
            else:
                reasons.append("All three washer heights pass")

        reports[station] = {
            "status": status,
            "reasons": reasons,
            "selected": selected,
            "missing_count": missing_count,
            "ng_positions": ng_positions,
            "model_failed": model_failed,
            "model_pass": model_pass,
            "status_anchor_boxes": station_data["status_anchor_boxes"],
            "all_washers": all_washers,
            "height_failures": height_failures,
        }

    return {"stations": reports}


def draw_inspection(
    frame,
    report: dict,
    draw_box: Callable,
    line_width: int = 3,
) -> None:
    """Draw per-washer heights and separate status panels for each station."""
    station_reports = report["stations"]
    for station in STATIONS:
        station_report = station_reports[station]
        for position in WASHER_POSITIONS:
            item = station_report["selected"][position]
            if item is None:
                continue
            is_ng = item["normalized_class"] in {"ng_washer", "ngwasher", "ng"}
            is_ng = is_ng or bool(item.get("height_failure"))
            color = RED if is_ng else GREEN if item["normalized_class"] == "washer" else BLUE
            details = []
            if SHOW_HEIGHT_PX:
                details.append(f"H={item['height_px']}px")
            if SHOW_CONFIDENCE:
                details.append(f"{item['confidence']:.2f}")
            label = " ".join(
                [f"{station.upper()} {position.upper()} {item['class_name']}", *details]
            )
            draw_box(frame, item["box"], label, color, line_width)

    frame_height, frame_width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = max(0.65, min(1.0, frame_width / 1500.0))
    thickness = 2
    for station in STATIONS:
        station_report = station_reports[station]
        status = station_report["status"]
        color = GREEN if status == "OKAY" else RED
        # Place station status above that station's FAILED/PASS box when present.
        # Otherwise anchor it above the highest washer box, falling back to the
        # top edge of that station's horizontal region.
        marker_boxes = station_report.get("status_anchor_boxes", [])
        if not marker_boxes:
            marker_boxes = [
                tuple(item["box"])
                for item in station_report["selected"].values()
                if item is not None
            ]
        if marker_boxes:
            anchor_x = int(sum((box[0] + box[2]) / 2 for box in marker_boxes) / len(marker_boxes))
            anchor_y = int(min(box[1] for box in marker_boxes))
        else:
            station_index = STATIONS.index(station)
            anchor_x = int((station_index + 0.5) * frame_width / len(STATIONS))
            anchor_y = 42
        label = f"{station.upper()}: {status}"
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
        x = max(2, min(frame_width - text_w - 8, anchor_x - text_w // 2))
        y = max(text_h + baseline + 6, anchor_y - 5)
        y = min(frame_height - 2, y)
        draw_label_background(
            frame, x - 3, y - text_h - baseline - 3,
            x + text_w + 3, y + 3,
        )
        cv2.putText(frame, label, (x, y - baseline), font, scale, (0, 0, 0),
                    thickness + 3, cv2.LINE_AA)
        cv2.putText(frame, label, (x, y - baseline), font, scale, color,
                    thickness, cv2.LINE_AA)
        reason = "; ".join(station_report["reasons"])
        if reason:
            cv2.putText(
                frame,
                reason[:72],
                (x, min(frame_height - 8, y + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.45, min(0.62, frame_width / 1800.0)),
                color,
                1,
                cv2.LINE_AA,
            )
