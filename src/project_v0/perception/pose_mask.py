from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray

type PoseRow = Mapping[str, str | int]
"""A pose CSV row: `Frame` and `{body,lh,rh}_{x,y,c}{i}` columns."""
type Point = tuple[int, int]
"""A keypoint in stored video pixels."""


class Keypoints(TypedDict):
    body: list[Point | None]
    lh: list[Point | None]
    rh: list[Point | None]


NOSE, NECK, R_SHOULDER, R_ELBOW, R_WRIST = range(5)
L_SHOULDER, L_ELBOW, L_WRIST, MID_HIP, R_HIP = range(5, 10)
L_HIP = 12
R_EYE, L_EYE, R_EAR, L_EAR = 15, 16, 17, 18


def _points(
    row: PoseRow,
    prefix: str,
    count: int,
    width: int,
    height: int,
    source_size: tuple[int, int],
    confidence: float,
) -> list[Point | None]:
    sx, sy = width / source_size[0], height / source_size[1]
    result: list[Point | None] = []
    for i in range(count):
        x = float(row[f"{prefix}_x{i}"])
        y = float(row[f"{prefix}_y{i}"])
        c = float(row[f"{prefix}_c{i}"])
        valid = c >= confidence and 0 < x < source_size[0] and 0 < y < source_size[1]
        result.append((round(x * sx), round(y * sy)) if valid else None)
    return result


def pose_keypoints(
    row: PoseRow,
    shape: tuple[int, ...],
    *,
    source_size: tuple[int, int] = (1920, 1080),
    confidence: float = 0.2,
) -> Keypoints:
    height, width = shape[:2]
    size = (width, height, source_size, confidence)
    return {
        "body": _points(row, "body", 25, *size),
        "lh": _points(row, "lh", 21, *size),
        "rh": _points(row, "rh", 21, *size),
    }


def presenter_mask(
    row: PoseRow,
    shape: tuple[int, ...],
    *,
    source_size: tuple[int, int] = (1920, 1080),
    confidence: float = 0.2,
) -> NDArray[np.uint8]:
    height, width = shape[:2]
    mask = np.zeros((height, width), np.uint8)
    points = pose_keypoints(row, shape, source_size=source_size, confidence=confidence)
    body = points["body"]

    def valid(i: int) -> bool:
        return body[i] is not None

    def point(i: int) -> Point:
        value = body[i]
        if value is None:
            raise ValueError(f"Missing joint {i}")
        return value

    shoulder_span = (
        np.linalg.norm(np.subtract(point(L_SHOULDER), point(R_SHOULDER)))
        if valid(L_SHOULDER) and valid(R_SHOULDER)
        else width * 0.12
    )
    scale = max(width * 0.07, min(width * 0.22, shoulder_span))
    thick_upper = round(max(12, scale * 0.32))
    thick_forearm = round(max(10, scale * 0.24))
    head_radius = round(max(25, scale * 0.35))

    if valid(R_SHOULDER) and valid(L_SHOULDER):
        right, left = point(R_SHOULDER), point(L_SHOULDER)
        if valid(R_HIP) and valid(L_HIP):
            lower_right, lower_left = point(R_HIP), point(L_HIP)
        elif valid(MID_HIP):
            lower_right = (point(MID_HIP)[0] + round(scale * 0.42), point(MID_HIP)[1])
            lower_left = (point(MID_HIP)[0] - round(scale * 0.42), point(MID_HIP)[1])
        else:
            bottom = min(
                height + round(scale * 0.2),
                round(max(right[1], left[1]) + scale * 2.15),
            )
            lower_right = (right[0], bottom)
            lower_left = (left[0], bottom)
        pad = round(scale * 0.10)
        polygon = np.array(
            [
                (right[0] - pad, right[1] - pad),
                (left[0] + pad, left[1] - pad),
                (lower_left[0] + pad, lower_left[1] + pad),
                (lower_right[0] - pad, lower_right[1] + pad),
            ],
            np.int32,
        )
        cv2.fillConvexPoly(mask, polygon, 255)
    elif valid(NECK) and (valid(R_SHOULDER) or valid(L_SHOULDER)):
        for shoulder in (R_SHOULDER, L_SHOULDER):
            if valid(shoulder):
                cv2.line(mask, point(NECK), point(shoulder), 255, thick_upper)

    for shoulder, elbow, wrist in (
        (R_SHOULDER, R_ELBOW, R_WRIST),
        (L_SHOULDER, L_ELBOW, L_WRIST),
    ):
        for a, b, thickness in (
            (shoulder, elbow, thick_upper),
            (elbow, wrist, thick_forearm),
        ):
            if valid(a) and valid(b):
                cv2.line(mask, point(a), point(b), 255, thickness, cv2.LINE_AA)
        if valid(wrist):
            cv2.circle(mask, point(wrist), round(thick_forearm * 0.65), 255, -1)

    face = [point(i) for i in (NOSE, R_EYE, L_EYE, R_EAR, L_EAR) if valid(i)]
    if face:
        centre = np.mean(face, axis=0)
        radius = head_radius
        side_view = 0.0
        if valid(NECK):
            neck_delta = np.subtract(point(NECK), centre)
            side_view = float(np.clip((abs(neck_delta[0]) / scale - 0.15) / 0.4, 0, 1))
            radius = round(
                min(
                    scale * 0.9,
                    max(
                        radius,
                        neck_delta[1] * 0.55,
                        abs(neck_delta[0]) * 1.1,
                    ),
                )
            )
            centre[0] += neck_delta[0] * 0.45 * side_view
        centre[1] -= radius * 0.3
        head = np.zeros_like(mask)
        cv2.ellipse(
            head,
            tuple(np.rint(centre).astype(int)),
            (round(radius * (1 + 0.25 * side_view)), round(radius * 1.3)),
            0,
            0,
            360,
            255,
            -1,
        )
        if valid(NOSE) and side_view > 0.5 and valid(NECK):
            nose_x = point(NOSE)[0]
            if point(NECK)[0] < nose_x:
                head[:, min(width, nose_x + 25) :] = 0
            else:
                head[:, : max(0, nose_x - 25)] = 0
        cv2.bitwise_or(mask, head, dst=mask)
        if valid(NECK):
            cv2.line(
                mask,
                tuple(np.rint(centre).astype(int)),
                point(NECK),
                255,
                round(radius * 1.2),
            )
    elif valid(NECK) and valid(R_SHOULDER) and valid(L_SHOULDER):
        neck = point(NECK)
        cv2.ellipse(
            mask,
            (neck[0], neck[1] - round(head_radius * 1.65)),
            (head_radius, round(head_radius * 1.45)),
            0,
            0,
            360,
            255,
            -1,
        )

    for hand, wrist in ((points["rh"], R_WRIST), (points["lh"], L_WRIST)):
        if not valid(wrist):
            continue
        nearby = [
            p
            for p in hand
            if p is not None
            and np.linalg.norm(np.subtract(p, point(wrist))) < scale * 0.85
        ]
        if len(nearby) < 3:
            continue
        hull = cv2.convexHull(np.array(nearby, np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        cv2.polylines(mask, [hull], True, 255, max(6, round(scale * 0.10)))
    return mask
