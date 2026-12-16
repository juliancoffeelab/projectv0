from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from .json_input import read
from .records import Trace, VideoInfo, View

type JSON = None | bool | int | float | str | list[JSON] | dict[str, JSON]
"""A parsed JSON value."""

COORDINATES = "source storage pixels, half-open xyxy"


def box(value: Sequence[float], bounds: Sequence[float] | None = None) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("rectangle must have four edges")
    result = list(map(float, value))
    x1, y1, x2, y2 = result
    if not all(math.isfinite(v) for v in result) or x2 <= x1 or y2 <= y1:
        raise ValueError("rectangle must be finite with positive area")
    if bounds is not None and (
        not (0 <= x1 < x2 <= bounds[0] and 0 <= y1 < y2 <= bounds[1])
    ):
        raise ValueError("rectangle outside its coordinate canvas")
    return result


def intersect(a: Sequence[float], b: Sequence[float]) -> list[float] | None:
    result = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    return result if result[2] > result[0] and result[3] > result[1] else None


def fit_rect(
    crop: Sequence[float],
    viewport: Sequence[float],
    sar: float = 1.0,
    *,
    integer: bool = False,
) -> list[float]:
    width, height = ((crop[2] - crop[0]) * sar, crop[3] - crop[1])
    vw, vh = (viewport[2] - viewport[0], viewport[3] - viewport[1])
    scale = min(vw / width, vh / height)
    w, h = (width * scale, height * scale)
    if integer:
        w, h = (max(1, min(int(vw), round(w))), max(1, min(int(vh), round(h))))
        x, y = (viewport[0] + (vw - w) // 2, viewport[1] + (vh - h) // 2)
    else:
        x, y = (viewport[0] + (vw - w) / 2, viewport[1] + (vh - h) / 2)
    return [
        max(viewport[0], x),
        max(viewport[1], y),
        min(viewport[2], x + w),
        min(viewport[3], y + h),
    ]


def integer(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def positive(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (not math.isfinite(value))
        or (value <= 0)
    ):
        raise ValueError(f"{label} must be finite and positive")
    return float(value)


def source(document: VideoInfo) -> VideoInfo:
    for name in ("width", "height", "frames"):
        integer(document[name], f"source {name}", 1)
    positive(document["fps"], "source fps")
    positive(document["sample_aspect_ratio"], "source sample aspect ratio")
    if not isinstance(document["id"], str) or not document["id"]:
        raise ValueError("source id is required")
    if re.fullmatch("[0-9a-f]{64}", document["sha256"]) is None:
        raise ValueError("source sha256 must identify the actual input bytes")
    return document


def header(document: Trace, schema: str) -> None:
    if document["schema"] != schema or document["coordinates"] != COORDINATES:
        raise ValueError("unsupported schema or coordinate convention")
    source(document["source"])


def validate_trace(document: Trace) -> Trace:
    header(document, "framing-trace-v1")
    src = document["source"]
    positive(document.get("output_fps", src["fps"]), "output fps")
    integer(document["output_size"][0], "output width", 1)
    integer(document["output_size"][1], "output height", 1)
    if len(document["output_size"]) != 2:
        raise ValueError("output_size must have two sides")
    rows = document["frames"]
    if not rows:
        raise ValueError("trace must contain frames")
    start = integer(rows[0]["source_frame"], "source frame")
    for index, row in enumerate(rows):
        if (
            integer(row["source_frame"], "source frame") != start + index
            or start + index >= src["frames"]
        ):
            raise ValueError("source frames must be contiguous, ordered and in range")
        if not row["views"]:
            raise ValueError("a trace frame must have at least one view")
        destinations: list[list[float]] = []
        for view in row["views"]:
            box(view["source"], (src["width"], src["height"]))
            destinations.append(box(view["destination"], document["output_size"]))
            if view["role"] not in ("material", "presenter"):
                raise ValueError("view role must be material or presenter")
        if any(
            (
                intersect(a, b) is not None
                for i, a in enumerate(destinations)
                for b in destinations[i + 1 :]
            )
        ):
            raise ValueError(
                "overlapping destination views need explicit compositing support"
            )
        for occluder in row.get("output_occluders", []):
            box(occluder, document["output_size"])
    return document


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recorded_path(value: str | Path) -> Path:
    root = Path(
        os.environ.get("DISSERTATION_ROOT", Path(__file__).resolve().parents[3])
    )
    path = str(value)
    marker = "/masters/dissertation/"
    if marker in path:
        path = path.split(marker, 1)[1]
    registry = root / "datasets/relocations.json"
    if registry.is_file():
        relocations = read(registry, dict[str, str])
        for old in sorted(relocations, key=len, reverse=True):
            if path == old or path.startswith(old + "/"):
                return root / (relocations[old] + path[len(old) :])
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


class NativeFiles:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.hashes: dict[str, str] = {}

    def record(self, name: str) -> Path:
        path = self.root / name
        self.hashes[name] = sha256(path)
        return path

    def json(self, name: str) -> JSON:
        value: JSON = json.loads(self.record(name).read_text())
        return value

    def lines(self, name: str) -> list[JSON]:
        with self.record(name).open() as stream:
            return [json.loads(line) for line in stream if line.strip()]


def _check_origin(
    src: VideoInfo, *, digest: str | None = None, path: str | Path | None = None
) -> str | None:
    if digest is not None:
        if digest != src["sha256"]:
            raise ValueError("native output belongs to different source bytes")
        return "producer_sha256"
    if path is not None:
        candidate = recorded_path(path)
        if candidate.is_file():
            if sha256(candidate) != src["sha256"]:
                raise ValueError("native input video differs from supplied source")
            return "current_recorded_path_bytes"
    return None


def _map_crop(
    crop: Sequence[float], canvas: Sequence[float], src: VideoInfo
) -> list[float]:
    box(crop, canvas)
    xscale, yscale = (src["width"] / canvas[0], src["height"] / canvas[1])
    return [
        float(crop[0] * xscale),
        float(crop[1] * yscale),
        float(crop[2] * xscale),
        float(crop[3] * yscale),
    ]


def _view(
    crop: Iterable[float],
    destination: Iterable[float],
    role: Literal["material", "presenter"] = "material",
) -> View:
    return {
        "role": role,
        "source": list(map(float, crop)),
        "destination": list(map(float, destination)),
    }
