from __future__ import annotations

import cv2
import numpy as np
from cv2.typing import MatLike

from ..records import Image
from . import EARLY_SECONDS

TAKES = "25 frames of the first EARLY_SECONDS, at half size"
PRODUCES = "the empty-scene image at half size"
LOOKAHEAD_SECONDS = EARLY_SECONDS
SAMPLES = 25


def empty_positions(span: int, fps: float) -> list[int]:
    return [
        round(float(seconds) * fps)
        for seconds in np.linspace(0, span / fps, SAMPLES, endpoint=False)
    ]


def half(frame: Image) -> MatLike:
    return cv2.resize(frame, None, fx=0.5, fy=0.5)


def empty_scene(halves: list[MatLike]) -> Image:
    if len(halves) < 3:
        raise ValueError("too few samples to estimate the empty scene")
    background: Image = np.asarray(np.median(np.stack(halves), axis=0), np.uint8)
    return background
