from __future__ import annotations

import importlib.util
import queue
import sys
import threading
import time
from abc import ABC, abstractmethod
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict, override

import cv2
import numpy as np

from ..evaluation_protocol import sha256
from ..json_input import read
from ..records import DetectorEvidence, DetectorSample, Image
from .coreml import RECEIPT, PackageEntry, package_sha256
from .head_hand_detector import (
    CoreMLHeadDetector,
    HeadDetector,
    TorchHeadDetector,
    first_head,
    select_hands,
)
from .interpolation import centroid
from .segmentation import (
    CoreMLSegmentation,
    PersonSegmentation,
    UltralyticsSegmentation,
    body_box,
)

if TYPE_CHECKING:
    from cv2.typing import MatLike

PROJECT = Path(__file__).resolve().parents[3]
MODELS = PROJECT / "models"
FILES = ("yolo11n-seg.pt", "head-yolov5x.torchscript")
COREML_FILES = ("yolo11n-seg.mlpackage", "head-yolov5x.mlpackage")


class ModelEntry(TypedDict):
    file: str
    sha256: str


def verify_coreml(hashes: dict[str, str]) -> None:
    stale = ValueError(
        f"CoreML models do not match models/{RECEIPT}; "
        "run scripts/export_coreml.py again"
    )
    if not (MODELS / RECEIPT).is_file():
        raise stale
    entries = {e["file"]: e for e in read(MODELS / RECEIPT, list[PackageEntry])}
    for name, source in zip(COREML_FILES, FILES, strict=True):
        entry = entries.get(name)
        if (
            entry is None
            or entry["source_sha256"] != hashes[source]
            or entry["sha256"] != package_sha256(MODELS / name)
        ):
            raise stale


class MakeHeads(Protocol):
    def __call__(
        self, *, confidence: float, iou: float, model_sha256: str
    ) -> HeadDetector: ...


def has_coreml() -> bool:
    return (
        sys.platform == "darwin"
        and importlib.util.find_spec("coremltools") is not None
        and all((MODELS / name).is_dir() for name in COREML_FILES)
    )


def require_runtime(backend: str = "yolo") -> None:
    if backend != "yolo":
        raise ValueError("pose_backend must be yolo")
    if any(not (MODELS / name).is_file() for name in FILES):
        raise ValueError(f"YOLO models missing in project/models: {FILES}")
    if not has_coreml() and importlib.util.find_spec("ultralytics") is None:
        raise ValueError("YOLO backend needs the ultralytics package")


class Detector(ABC):
    stride: int
    display_width: int

    @abstractmethod
    def load(self) -> None:
        pass

    @abstractmethod
    def detect(self, frame: Image) -> DetectorSample:
        pass

    @abstractmethod
    def evidence(self, frames: int) -> DetectorEvidence:
        pass


class YoloDetector(Detector):
    segmentation: PersonSegmentation
    head_model: HeadDetector
    hashes: dict[str, str]
    device: str

    def __init__(
        self, *, stride: int, size: tuple[int, int], sample_aspect_ratio: float
    ) -> None:
        self.stride = stride
        self.width, self.height = size
        self.display_width = round(self.width * sample_aspect_ratio)
        self.small = (self.display_width // 4, self.height // 4)
        self.loaded = False
        self.seconds = 0.0
        self.samples = self.masks = self.heads = self.hands = 0

    @override
    def load(self) -> None:
        if self.loaded:
            return
        started = time.monotonic()
        manifest = read(MODELS / "manifest.json", list[ModelEntry])
        self.hashes = {name: sha256(MODELS / name) for name in FILES}
        if any(
            e["sha256"] != self.hashes[e["file"]]
            for e in manifest
            if e["file"] in self.hashes
        ):
            raise ValueError("YOLO11 model does not match models/manifest.json")
        heads: MakeHeads
        if has_coreml():
            verify_coreml(self.hashes)
            self.device = "coreml"
            self.segmentation = CoreMLSegmentation(MODELS / COREML_FILES[0])
            heads = partial(CoreMLHeadDetector, MODELS / COREML_FILES[1])
        else:
            import torch

            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            self.segmentation = UltralyticsSegmentation(MODELS / FILES[0], self.device)
            heads = partial(TorchHeadDetector, MODELS / FILES[1], device=self.device)
        self.head_model = heads(
            confidence=0.25, iou=0.45, model_sha256=self.hashes[FILES[1]]
        )
        self.seconds += time.monotonic() - started
        self.loaded = True

    @override
    def detect(self, frame: Image) -> DetectorSample:
        if not self.loaded:
            self.load()
        started = time.monotonic()
        seen: MatLike = frame
        if self.display_width != self.width:
            seen = cv2.resize(frame, (self.display_width, self.height))
        mask = self.segmentation.mask(seen, self.small)
        detections = self.head_model.detect(seen)
        head = first_head(detections)
        hands = select_hands(detections, mask, head, self.width / self.display_width)
        centre = centroid(mask)
        self.samples += 1
        self.masks += centre is not None
        self.heads += head is not None
        self.hands += bool(hands)
        sample = DetectorSample(
            mask=np.packbits(mask),
            shape=self.small[::-1],
            centre=centre,
            body=body_box(mask, self.small),
            head=head,
            hands=hands,
        )
        self.seconds += time.monotonic() - started
        return sample

    @override
    def evidence(self, frames: int) -> DetectorEvidence:
        assert self.loaded, (
            "every run detects frame 0, which loads the models; not loaded means "
            "evidence was asked for before the first frame was detected"
        )
        return {
            "backend": "yolo11n_seg_yolov5x_heads",
            "device": self.device,
            "detector_stride": self.stride,
            "frames": frames,
            "detector_frames": self.samples,
            "mask_frames": self.masks,
            "head_frames": self.heads,
            "hand_frames": self.hands,
            "model_sha256": self.hashes,
            "seconds": self.seconds,
            "input_size": [self.display_width, self.height],
        }


class DetectorThread:
    def __init__(self, detector: Detector) -> None:
        self.detector = detector
        self.inbox: queue.Queue[Image | None] = queue.Queue()
        self.outbox: queue.Queue[DetectorSample | BaseException] = queue.Queue()
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()

    def work(self) -> None:
        try:
            self.detector.load()
            while (frame := self.inbox.get()) is not None:
                self.outbox.put(self.detector.detect(frame))
        except BaseException as error:
            self.outbox.put(error)

    def put(self, frame: Image) -> None:
        self.inbox.put(frame)

    def ready(self) -> bool:
        return not self.outbox.empty()

    def take(self) -> DetectorSample:
        item = self.outbox.get()
        if isinstance(item, BaseException):
            raise RuntimeError("YOLO detector pass failed") from item
        return item

    def stop(self) -> None:
        self.inbox.put(None)
        self.thread.join()
