from __future__ import annotations

from typing import TYPE_CHECKING

import cv2

if TYPE_CHECKING:
    from cv2.typing import MatLike


def letterbox(frame: MatLike, size: int) -> tuple[MatLike, float, tuple[int, int]]:
    height, width = frame.shape[:2]
    ratio = min(size / width, size / height)
    scaled = (round(width * ratio), round(height * ratio))
    dx, dy = (size - scaled[0]) / 2, (size - scaled[1]) / 2
    left, top = round(dx - 0.1), round(dy - 0.1)
    image = cv2.resize(frame, scaled, interpolation=cv2.INTER_LINEAR)
    image = cv2.copyMakeBorder(
        image,
        top,
        round(dy + 0.1),
        left,
        round(dx + 0.1),
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return image, ratio, (left, top)
