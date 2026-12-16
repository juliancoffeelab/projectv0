from __future__ import annotations

from .records import Box as Box
from .records import Image

Frame = Image


def clip_box(box: tuple[float, ...], width: int, height: int) -> Box:
    x1, y1, x2, y2 = box
    x1, y1 = max(0, min(width - 1, round(x1))), max(0, min(height - 1, round(y1)))
    x2, y2 = max(x1 + 1, min(width, round(x2))), max(y1 + 1, min(height, round(y2)))
    return x1, y1, x2, y2
