from __future__ import annotations

import math
from typing import NamedTuple

from .framing.crop_planner import TRAIL_SECONDS
from .records import Settings

SETTINGS = {
    "board_model",
    "presenter_absence_seconds",
    "transition_seconds",
    "pose_backend",
    "detector_stride",
    "board_json",
    "trail_seconds",
    "smoothing",
    "head_rule",
}


class PlannerSettings(NamedTuple):
    presenter_absence_seconds: float
    transition_seconds: float
    head_source: str
    trail_seconds: float
    smoothing: str
    head_rule: str


def planner_settings(settings: Settings) -> PlannerSettings:
    absence = float(settings.get("presenter_absence_seconds", 0.0))
    transition = float(settings.get("transition_seconds", 0.6))
    if (
        not math.isfinite(absence)
        or absence < 0
        or not math.isfinite(transition)
        or transition <= 0
    ):
        raise ValueError("Invalid absence or transition duration")
    trail = float(settings.get("trail_seconds", TRAIL_SECONDS))
    if not math.isfinite(trail) or trail <= 0:
        raise ValueError("trail_seconds must be finite and positive")
    return PlannerSettings(
        presenter_absence_seconds=absence,
        transition_seconds=transition,
        head_source="runtime_yolov5x_heads",
        trail_seconds=trail,
        smoothing=settings.get("smoothing", "calm"),
        head_rule=settings.get("head_rule", "board"),
    )


class Choices(NamedTuple):
    stride: int
    backend: str


def checked(settings: Settings) -> Choices:
    if set(settings) - SETTINGS:
        raise ValueError(
            f"Unknown runtime settings: {sorted(set(settings) - SETTINGS)}"
        )
    planner_settings(settings)
    stride = settings.get("detector_stride", 4)
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("detector_stride must be a positive integer")
    return Choices(stride, settings.get("pose_backend", "yolo"))
