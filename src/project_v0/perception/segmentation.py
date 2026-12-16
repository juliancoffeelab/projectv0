from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, override

import cv2
import numpy as np
from numpy.typing import NDArray

from ..records import BodyBox
from . import coreml
from .letterbox import letterbox

if TYPE_CHECKING:
    from pathlib import Path

    import torch
    from cv2.typing import MatLike
    from PIL import Image as PILImage

TAKES = "one detector frame (display width)"
PRODUCES = "the person mask at 1/4 scale and its body box"
LOOKAHEAD_SECONDS = 0.0

INPUT_SIZE = 640
CONFIDENCE = 0.25
BOX_ROWS = 4
CLASS_ROWS = 80
PERSON_ROW = BOX_ROWS


class SegmentationMasks(Protocol):
    @property
    def xy(self) -> Sequence[NDArray[np.float32]]: ...


class SegmentationBoxes(Protocol):
    @property
    def conf(self) -> torch.Tensor: ...

    def __len__(self) -> int: ...


class SegmentationResult(Protocol):
    @property
    def masks(self) -> SegmentationMasks | None: ...

    @property
    def boxes(self) -> SegmentationBoxes: ...


class SegmentationModel(Protocol):
    def predict(
        self,
        source: MatLike,
        *,
        imgsz: int,
        device: str,
        conf: float,
        classes: list[int],
        retina_masks: bool,
        verbose: bool,
    ) -> Sequence[SegmentationResult]: ...


def decode_person_mask(
    preds: NDArray[np.float32],
    protos: NDArray[np.float32],
    small: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    frame_shape: tuple[int, int],
    *,
    conf: float = CONFIDENCE,
) -> NDArray[np.uint8]:
    det = preds[0]
    scores = det[PERSON_ROW]
    best = int(np.argmax(scores))
    if float(scores[best]) < conf:
        return np.zeros(small[::-1], np.uint8)
    cx, cy, bw, bh = (float(v) for v in det[:BOX_ROWS, best])
    coeffs = det[BOX_ROWS + CLASS_ROWS :, best]
    proto = protos[0]
    logits = np.tensordot(coeffs, proto, axes=1).astype(np.float32, copy=False)
    fh, fw = frame_shape
    mh, mw = logits.shape
    scale_x, scale_y = mw / INPUT_SIZE, mh / INPUT_SIZE
    pad_x, pad_y = pad
    x0 = max(0, round(pad_x * scale_x))
    y0 = max(0, round(pad_y * scale_y))
    x1 = min(mw, round((pad_x + fw * ratio) * scale_x))
    y1 = min(mh, round((pad_y + fh * ratio) * scale_y))
    unpadded = logits[y0:y1, x0:x1]
    resized = cv2.resize(unpadded, small, interpolation=cv2.INTER_LINEAR)
    sw, sh = small
    sx, sy = sw / (fw * ratio), sh / (fh * ratio)
    bx1 = max(0, int(np.floor((cx - bw / 2 - pad_x) * sx)))
    by1 = max(0, int(np.floor((cy - bh / 2 - pad_y) * sy)))
    bx2 = min(sw, int(np.ceil((cx + bw / 2 - pad_x) * sx)))
    by2 = min(sh, int(np.ceil((cy + bh / 2 - pad_y) * sy)))
    mask = np.zeros((sh, sw), np.uint8)
    if bx2 > bx1 and by2 > by1:
        mask[by1:by2, bx1:bx2] = (resized[by1:by2, bx1:bx2] > 0.0).astype(np.uint8)
    return mask


class PersonSegmentation(ABC):
    @abstractmethod
    def mask(self, frame: MatLike, small: tuple[int, int]) -> NDArray[np.uint8]:
        pass


class CoreMLSegmentation(PersonSegmentation):
    def __init__(self, model: Path) -> None:
        loaded: coreml.Loaded[PILImage.Image] = coreml.load(model)
        ranks = {len(shape): name for name, shape in loaded.outputs.items()}
        assert len(loaded.outputs) == 2 and set(ranks) == {3, 4}, (
            f"{model.name} must give predictions (rank 3) and mask prototypes "
            f"(rank 4); it gives {loaded.outputs}"
        )
        self.model, self.input = loaded.model, loaded.input
        self.preds, self.protos = ranks[3], ranks[4]

    @override
    def mask(self, frame: MatLike, small: tuple[int, int]) -> NDArray[np.uint8]:
        from PIL import Image

        image, ratio, pad = letterbox(frame, INPUT_SIZE)
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        outputs = self.model.predict({self.input: pil})
        return decode_person_mask(
            outputs[self.preds],
            outputs[self.protos],
            small,
            ratio,
            pad,
            (frame.shape[0], frame.shape[1]),
        )


class UltralyticsSegmentation(PersonSegmentation):
    def __init__(self, model: Path, device: str) -> None:
        from ultralytics import YOLO

        self.model: SegmentationModel = YOLO(str(model))
        self.device = device

    @override
    def mask(self, frame: MatLike, small: tuple[int, int]) -> NDArray[np.uint8]:
        seg = self.model.predict(
            frame,
            imgsz=INPUT_SIZE,
            device=self.device,
            conf=CONFIDENCE,
            classes=[0],
            retina_masks=False,
            verbose=False,
        )[0]
        mask = np.zeros(small[::-1], np.uint8)
        if seg.masks is not None and len(seg.boxes):
            poly = seg.masks.xy[int(seg.boxes.conf.argmax())]
            if len(poly) >= 3:
                cv2.fillPoly(mask, [np.round(poly / 4).astype(np.int32)], 1)
        return mask


def body_box(mask: NDArray[np.uint8], small: tuple[int, int]) -> BodyBox | None:
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    fx, fy = 1920 / small[0], 1080 / small[1]
    return {"box": [x * fx, y * fy, (x + w) * fx, (y + h) * fy]}
