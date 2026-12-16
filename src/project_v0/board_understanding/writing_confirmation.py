from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple, NotRequired, TypedDict, override

from ..records import (
    ActivityEvidence,
    BoardGeometry,
    ConfirmedRow,
    FloatRect,
    Measurement,
    Rect,
    SectionsRow,
)
from ..stepping import Sliding, Stepper
from .active_region import ActiveClusterTracker, active_sections_for

TAKES = "active-ink boxes, ink boxes and presenter boxes up to 29 s ahead"
PRODUCES = "accepted active-ink boxes, their evidence and the active region on them"
LOOKAHEAD_SECONDS = 29.0
CHECK_SECONDS = (12, 16, 20, 24, 28)


class PersistenceSample(TypedDict):
    frame: int
    ink_boxes: NotRequired[list[Rect]]
    presenter: NotRequired[Sequence[float] | None]
    end: NotRequired[bool]


class Classification(TypedDict):
    status: str
    reason: str
    anchor_frame: int
    measurements: list[Measurement]
    occluded_frames: list[int]
    missing_presenter_frames: list[int]
    past_end_frames: list[int]


def overlap(a: Rect, b: Sequence[float]) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def coverage(box: Rect, ink: list[Rect]) -> float:
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area <= 0:
        raise ValueError("Degenerate activity box")
    clipped = [
        [max(box[0], r[0]), max(box[1], r[1]), min(box[2], r[2]), min(box[3], r[3])]
        for r in ink
        if overlap(box, r) > 0
    ]
    xs = sorted({r[i] for r in clipped for i in (0, 2)})
    total = 0.0
    for left, right in zip(xs, xs[1:], strict=False):
        ys = sorted((r[1], r[3]) for r in clipped if r[0] < right and r[2] > left)
        end: float = -math.inf
        for top, bottom in ys:
            total += (right - left) * max(0, bottom - max(top, end))
            end = max(end, bottom)
    return total / area


def classify(
    box: Rect, samples: list[PersistenceSample], anchor: int, stride: int
) -> Classification:
    supported: list[int] = []
    absent: list[int] = []
    ambiguous: list[int] = []
    occluded: list[int] = []
    missing: list[int] = []
    past_end: list[int] = []
    measurements: list[Measurement] = []
    area = (box[2] - box[0]) * (box[3] - box[1])
    for sample in samples:
        frame = sample["frame"]
        if sample.get("end"):
            past_end.append(frame)
            continue
        presenter = sample.get("presenter")
        if presenter is None:
            missing.append(frame)
            continue
        obscured = overlap(box, presenter) / area
        if obscured > 0.05:
            occluded.append(frame)
            continue
        fraction = coverage(box, sample["ink_boxes"])
        measurements.append(
            {
                "frame": frame,
                "ink_coverage": round(fraction, 5),
                "presenter_overlap": round(obscured, 5),
            }
        )
        if fraction >= 0.15:
            supported.append(frame)
        elif fraction <= 0.02:
            absent.append(frame)
        else:
            ambiguous.append(frame)

    def separated(values: list[int]) -> bool:
        return len(values) >= 2 and max(values) - min(values) >= stride * 3

    if separated(supported):
        status = "supported"
    elif not supported and separated(absent):
        status = "suspect"
    else:
        status = "unresolved"
    if status == "supported":
        reason = "ink_in_multiple_later_clear_views"
    elif status == "suspect":
        reason = "no_ink_in_multiple_later_clear_views"
    elif supported or absent or ambiguous:
        reason = "insufficient_or_conflicting_clear_evidence"
    elif past_end and not (occluded or missing):
        reason = "end_of_lecture"
    elif occluded:
        reason = "later_views_occluded"
    else:
        reason = "later_presenter_observations_missing"
    return {
        "status": status,
        "reason": reason,
        "anchor_frame": anchor,
        "measurements": measurements,
        "occluded_frames": occluded,
        "missing_presenter_frames": missing,
        "past_end_frames": past_end,
    }


class CheckInput(NamedTuple):
    ink_boxes: list[Rect]
    presenter: FloatRect | None


def check_frames(fps: float) -> tuple[int, list[int]]:
    stride = round(fps)
    return stride, [round(seconds * fps / stride) * stride for seconds in CHECK_SECONDS]


class Checks(Sliding[CheckInput, list[PersistenceSample]]):
    def __init__(self, fps: float) -> None:
        self.stride, self.checks = check_frames(fps)
        super().__init__(self.stride + self.checks[-1], 0)
        self.future: dict[int, PersistenceSample] = {}
        self.anchor: int | None = None

    @override
    def tick(self, item: CheckInput) -> list[list[PersistenceSample]]:
        frame = self.inputs.end
        if frame % self.stride == 0:
            self.future[frame] = {
                "frame": frame,
                "ink_boxes": item.ink_boxes,
                "presenter": item.presenter,
            }
        return super().tick(item)

    @override
    def step(self, index: int) -> list[PersistenceSample]:
        stride, end = self.stride, self.inputs.end
        anchor = (index // stride + 1) * stride
        if anchor != self.anchor:
            self.anchor = anchor
            for old in [k for k in self.future if k < anchor]:
                del self.future[old]
        samples: list[PersistenceSample] = []
        for offset in self.checks:
            check = anchor + offset
            samples.append(
                self.future.get(check, {"frame": check, "end": check >= end})
            )
        return samples


class ConfirmationInput(NamedTuple):
    row: SectionsRow
    samples: list[PersistenceSample]


class Confirmation(Stepper[ConfirmationInput, ConfirmedRow]):
    lookahead = 0

    def __init__(self, geometry: BoardGeometry, fps: float) -> None:
        self.stride = round(fps)
        self.tracker = ActiveClusterTracker(geometry, fps)
        self.cache: dict[tuple[int, ...], Classification] = {}
        self.cache_anchor: int | None = None
        self.frame = 0

    @override
    def finish(self) -> list[ConfirmedRow]:
        return []

    @override
    def tick(self, item: ConfirmationInput) -> list[ConfirmedRow]:
        row, samples, stride = item.row, item.samples, self.stride
        frame = row["lecture_frame"]
        assert frame == self.frame, (
            "rows come for consecutive frames from 0, so a lecture frame "
            "is its index; another value means rows were skipped or reordered"
        )
        self.frame += 1
        anchor = (frame // stride + 1) * stride
        if anchor != self.cache_anchor:
            self.cache, self.cache_anchor = {}, anchor
        accepted: list[Rect]
        evidence: list[ActivityEvidence]
        original, accepted, evidence = row["active_boxes"], [], []
        for index_, box in enumerate(original):
            key = tuple(box)
            if key not in self.cache:
                self.cache[key] = classify(box, samples, anchor, stride)
            audit = self.cache[key]
            evidence.append({"source_index": index_, "bbox": box, **audit})
            if audit["status"] == "supported":
                accepted.append(box)
        clusters, latest = self.tracker.update(frame, accepted, row["sections"])
        sections, latest_section = active_sections_for(
            row["sections"], clusters, latest
        )
        return [
            {
                **row,
                "active_boxes_original": original,
                "active_boxes": accepted,
                "activity_evidence": evidence,
                "active_clusters": clusters,
                "latest_active_cluster_id": latest,
                "active_sections": sections,
                "latest_active_section_id": latest_section,
            }
        ]
