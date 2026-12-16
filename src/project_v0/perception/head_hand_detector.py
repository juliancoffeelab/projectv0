from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, TypedDict, override

import cv2
import numpy as np
from numpy.typing import NDArray

from project_v0.boxes import clip_box

from ..json_input import read
from ..records import Detection, HandPoint
from . import coreml
from .letterbox import letterbox

if TYPE_CHECKING:
    from pathlib import Path

    import torch
    from cv2.typing import MatLike

CLASSES = ("front face", "right face", "left face", "hand", "back of head")

TAKES = "one detector frame (display width) and its person mask"
PRODUCES = "the head box and at most two hand points"
LOOKAHEAD_SECONDS = 0.0


class TorchscriptEntry(TypedDict):
    file: str
    sha256: str
    input_size: int


class HeadManifest(TypedDict):
    classes: list[str]
    torchscript: TorchscriptEntry


def decode(
    raw: NDArray[np.float32],
    shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    confidence: float,
    iou: float,
) -> list[Detection]:
    height, width = shape
    predictions = raw.reshape(-1, 10)
    predictions = predictions[np.all(np.isfinite(predictions), axis=1)]
    labels = np.argmax(predictions[:, 5:], axis=1)
    scores = predictions[:, 4] * predictions[np.arange(len(predictions)), labels + 5]
    boxes = predictions[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    candidates: list[Detection] = []
    for label in range(5):
        indices = np.where((labels == label) & (scores >= confidence))[0]
        if not len(indices):
            continue
        keep = cv2.dnn.NMSBoxes(
            boxes[indices].tolist(), scores[indices].tolist(), confidence, iou
        )
        for local in np.asarray(keep).reshape(-1):
            index = indices[int(local)]
            x, y, w, h = boxes[index]
            if w <= 0 or h <= 0:
                continue
            box = clip_box(
                (
                    (x - pad[0]) / ratio,
                    (y - pad[1]) / ratio,
                    (x + w - pad[0]) / ratio,
                    (y + h - pad[1]) / ratio,
                ),
                width,
                height,
            )
            candidates.append(
                {
                    "box": list(box),
                    "class": CLASSES[label],
                    "confidence": float(scores[index]),
                }
            )
    return sorted(candidates, key=lambda row: row["confidence"], reverse=True)


class HeadDetector(ABC):
    def __init__(
        self, model: Path, confidence: float, iou: float, *, model_sha256: str
    ) -> None:
        manifest = read(model.with_name("head-model.json"), HeadManifest)
        if manifest["classes"] != list(CLASSES):
            raise ValueError("Head model does not match its pinned manifest")
        if model_sha256 != manifest["torchscript"]["sha256"]:
            raise ValueError("Head model does not match its pinned manifest")
        if not 0 < confidence < 1 or not 0 < iou < 1:
            raise ValueError("Head confidence and NMS IoU must be between zero and one")
        self.size = manifest["torchscript"]["input_size"]
        self.confidence, self.iou = confidence, iou

    @abstractmethod
    def infer(self, blob: NDArray[np.float32]) -> NDArray[np.float32]:
        pass

    def detect(self, frame: MatLike) -> list[Detection]:
        image, ratio, pad = letterbox(frame, self.size)
        blob = np.asarray(
            cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True), dtype=np.float32
        )
        return decode(
            self.infer(blob), frame.shape[:2], ratio, pad, self.confidence, self.iou
        )


class CoreMLHeadDetector(HeadDetector):
    def __init__(
        self, model: Path, confidence: float, iou: float, *, model_sha256: str
    ) -> None:
        super().__init__(model, confidence, iou, model_sha256=model_sha256)
        loaded: coreml.Loaded[NDArray[np.float32]] = coreml.load(model)
        assert len(loaded.outputs) == 1, f"{model.name} must give one output"
        self.model, self.input = loaded.model, loaded.input
        (self.output,) = loaded.outputs

    @override
    def infer(self, blob: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.asarray(
            self.model.predict({self.input: blob})[self.output], dtype=np.float32
        )


class TorchHeadDetector(HeadDetector):
    def __init__(
        self,
        model: Path,
        confidence: float,
        iou: float,
        device: str = "mps",
        *,
        model_sha256: str,
    ) -> None:
        super().__init__(model, confidence, iou, model_sha256=model_sha256)
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
        import torch

        cv2.setNumThreads(2)
        torch.set_num_threads(2)
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError(
                "MPS GPU is unavailable; set head_device explicitly for this machine"
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA GPU is unavailable")
        if device not in {"mps", "cuda", "cpu"}:
            raise ValueError("head_device must be mps, cuda or cpu")
        self.torch = torch
        self.device = torch.device(device)
        self.model: torch.jit.ScriptModule = torch.jit.load(  # type: ignore[no-untyped-call]
            str(model), map_location=self.device
        ).eval()

    @override
    def infer(self, blob: NDArray[np.float32]) -> NDArray[np.float32]:
        tensor = self.torch.from_numpy(blob).to(self.device)
        with self.torch.inference_mode():
            prediction: torch.Tensor = self.model(tensor)[0]
        if prediction.device.type != self.device.type:
            raise RuntimeError("Head inference ran on an unexpected device")
        return prediction.cpu().numpy()


def first_head(detections: list[Detection]) -> Detection | None:
    return next((d for d in detections if d["class"] != "hand"), None)


def select_hands(
    detections: list[Detection],
    mask: NDArray[np.uint8],
    head: Detection | None,
    sx: float,
) -> list[HandPoint]:
    hands: list[HandPoint] = []
    for d in detections:
        if d["class"] != "hand" or d["confidence"] < 0.3:
            continue
        x1, y1, x2, y2 = d["box"]
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        if head is not None:
            hx1, hy1, hx2, hy2 = head["box"]
            span = 2.0 * (hx2 - hx1)
            low = hy2 + 0.3 * (hy2 - hy1) + 0.8 * span
            if y > low and abs(x - (hx1 + hx2) / 2) < 0.7 * span:
                continue
        pad = 0.25 * max(x2 - x1, y2 - y1)
        box = [max(0, round(v / 4)) for v in (x1 - pad, y1 - pad, x2 + pad, y2 + pad)]
        if mask[box[1] : box[3] + 1, box[0] : box[2] + 1].any():
            hands.append([x * sx, y, d["confidence"]])
    return hands[:2]
