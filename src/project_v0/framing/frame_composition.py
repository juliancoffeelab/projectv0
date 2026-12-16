from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np
from cv2.typing import MatLike

from ..evaluation_protocol import fit_rect
from ..records import Decision, FloatBox, Image, View

TAKES = "the camera crop, panel and face of a frame"
PRODUCES = "the views of the output frame"
LOOKAHEAD_SECONDS = 0.0

OUTPUT_SIZE: list[int] = [1280, 720]

type Role = Literal["material", "presenter"]
type Composition = tuple[
    FloatBox, FloatBox | None, bool, float, Literal["left", "right"], list[int]
]
"""`composition_views` arguments: crop, face, panel, pixel aspect, panel side
and panel spaces."""


def layout(decision: Decision, pixel_aspect: float) -> Composition:
    return (
        decision["crop"],
        decision.get("panel_head") or decision["face"],
        decision["panel"],
        pixel_aspect,
        decision["panel_side"] or "right",
        decision["panel_spaces"],
    )


def composition_views(
    crop: FloatBox,
    face: FloatBox | None,
    panel: bool,
    pixel_aspect: float = 1.0,
    panel_side: str = "right",
    panel_spaces: Sequence[int] | None = None,
) -> list[View]:
    left, right = (
        panel_spaces
        if panel_spaces is not None
        else (
            (256, 0)
            if panel and panel_side == "left"
            else (0, 256)
            if panel
            else (0, 0)
        )
    )
    specifications: list[tuple[Role, FloatBox, list[int]]] = [
        ("material", crop, [left, 0, 1280 - right, 720])
    ]
    if panel and face is not None:
        x = 8 if panel_side == "left" else 1032
        specifications.append(("presenter", face, [x, 240, x + 240, 480]))
    views: list[View] = []
    for role, region, viewport in specifications:
        corrected_width = max(1, round((region[2] - region[0]) * pixel_aspect))
        effective_sar = corrected_width / (region[2] - region[0])
        views.append(
            {
                "role": role,
                "source": list(region),
                "destination": fit_rect(region, viewport, effective_sar, integer=True),
            }
        )
    return views


def render_composition(
    frame: Image,
    crop: FloatBox,
    face: FloatBox | None,
    panel: bool,
    pixel_aspect: float = 1.0,
    panel_side: str = "right",
    panel_spaces: Sequence[int] | None = None,
) -> Image:
    output = np.full((720, 1280, 3), 24, np.uint8)
    for view in composition_views(
        crop, face, panel, pixel_aspect, panel_side, panel_spaces
    ):
        x1, y1, x2, y2 = map(int, view["source"])
        image: MatLike = frame[y1:y2, x1:x2]
        corrected_w = max(1, round(image.shape[1] * pixel_aspect))
        if corrected_w != image.shape[1]:
            image = cv2.resize(image, (corrected_w, image.shape[0]))
        a, b, c, d = map(int, view["destination"])
        output[b:d, a:c] = cv2.resize(
            image, (c - a, d - b), interpolation=cv2.INTER_LINEAR
        )
    return output


def compose(frame: Image, decision: Decision, pixel_aspect: float) -> Image:
    return render_composition(frame, *layout(decision, pixel_aspect))
