from __future__ import annotations

from typing import TypedDict

import cv2
import numpy as np
from cv2.typing import MatLike

from ..records import BoardGeometry, Image, Mask, Rect

TAKES = "frame, board geometry and presenter mask"
PRODUCES = "ink boxes"
LOOKAHEAD_SECONDS = 0.0


class InkBox(TypedDict):
    bbox: Rect


def board_mask(entry: BoardGeometry) -> Mask:
    width, height = entry["size"]
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = entry["board"]
    mask[y1:y2, x1:x2] = 255
    for x1, y1, x2, y2 in entry["exclude"].values():
        mask[y1:y2, x1:x2] = 0
    return mask


def box_record(x1: int, y1: int, x2: int, y2: int) -> InkBox:
    return {"bbox": [x1, y1, x2, y2]}


BLACKHAT_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (29, 3))
DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


def radius(kernel: MatLike, axis: int) -> int:
    return int(kernel.shape[axis]) // 2


ROI_PAD = tuple(
    max(radius(BLACKHAT_KERNEL, axis), radius(CLOSE_KERNEL, axis) + 1)
    for axis in (0, 1)
)


def morphological_cc_boxes(frame: Image, mask: MatLike) -> list[InkBox]:
    valid_rows = np.flatnonzero(np.any(mask != 0, axis=1))
    if valid_rows.size == 0:
        return []
    valid_cols = np.flatnonzero(np.any(mask != 0, axis=0))
    board_top = int(valid_rows[0])
    frame_h, frame_w = mask.shape[:2]
    pad_y, pad_x = ROI_PAD
    ry1 = max(0, board_top - pad_y)
    ry2 = min(frame_h, int(valid_rows[-1]) + 1 + pad_y)
    rx1 = max(0, int(valid_cols[0]) - pad_x)
    rx2 = min(frame_w, int(valid_cols[-1]) + 1 + pad_x)

    def in_frame(x: int, y: int, width: int, height: int) -> InkBox:
        x1, y1 = int(x) + rx1, int(y) + ry1
        return box_record(x1, y1, x1 + int(width), y1 + int(height))

    def is_top_rail(box: InkBox) -> bool:
        x1, y1, x2, y2 = box["bbox"]
        width, height = x2 - x1, y2 - y1
        return y1 <= board_top + 2 and (
            (width > 200 and height <= 25) or (width > 0.6 * frame_w and height <= 45)
        )

    lightness = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2LAB)[:, :, 0]
    blackhat = cv2.morphologyEx(lightness, cv2.MORPH_BLACKHAT, BLACKHAT_KERNEL)
    strokes = (
        np.asarray((blackhat > 18) & (mask[ry1:ry2, rx1:rx2] != 0), dtype=np.uint8)
        * 255
    )

    count, labels, raw_stats, _ = cv2.connectedComponentsWithStats(strokes)
    widths, heights, areas = raw_stats[:, 2], raw_stats[:, 3], raw_stats[:, 4]
    long_lines = ((heights > 250) & (heights > 8 * widths)) | (
        (widths > 500) & (heights < 12)
    )
    long_lines[0] = False
    keep = (areas >= 3) & ~long_lines
    keep[0] = False
    cleaned = np.asarray(keep[labels], dtype=np.uint8) * 255

    grouped = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, CLOSE_KERNEL)
    grouped = cv2.dilate(grouped, DILATE_KERNEL)
    count, _, stats, _ = cv2.connectedComponentsWithStats(grouped)
    boxes: list[InkBox] = []
    for x, y, width, height, area in stats[1:count]:
        box = in_frame(x, y, width, height)
        if width < 8 or height < 5 or area < 40 or is_top_rail(box):
            continue
        boxes.append(box)
    for x, y, width, height, area in raw_stats[long_lines]:
        box = in_frame(x, y, width, height)
        if area >= 40 and not is_top_rail(box):
            boxes.append(box)
    return boxes


def visible_boxes(
    boxes: list[Rect], presenter: MatLike, *, max_covered: float = 0.55
) -> list[Rect]:
    kept: list[Rect] = []
    for x1, y1, x2, y2 in boxes:
        if x2 <= x1 or y2 <= y1:
            continue
        covered = cv2.countNonZero(presenter[y1:y2, x1:x2])
        if covered / ((x2 - x1) * (y2 - y1)) <= max_covered:
            kept.append([x1, y1, x2, y2])
    return kept
