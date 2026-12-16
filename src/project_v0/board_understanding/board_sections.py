from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Literal, TypedDict, override

from ..records import BoardGeometry, InkRow, Rect, SectionRecord, SectionsRow
from ..stepping import Stepper
from .active_region import ActiveClusterTracker, active_sections_for

EMPTY_GRACE_SECONDS = 15
DIVIDER_GRACE_SECONDS = 12

TAKES = "ink boxes, every frame"
PRODUCES = "board sections with stable IDs"
LOOKAHEAD_SECONDS = 0.0


class SectionStart(TypedDict):
    event: Literal["start"]
    id: int
    lecture_frame: int
    bbox: Rect


class SectionEnd(TypedDict):
    event: Literal["end"]
    id: int
    lecture_frame: int
    last_observed_frame: int
    reason: str


type SectionEvent = SectionStart | SectionEnd


def box_area(box: Rect) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def section_proposals(
    ink_boxes: list[Rect], board: Rect, splits: list[int]
) -> list[Rect | None]:
    left, top, right, bottom = board
    width, height = right - left, bottom - top
    margin = round(45 * width / 1405)
    inner_left, inner_right = left + margin, right - 12
    boundaries = [inner_left] + splits + [inner_right]
    regions: list[Rect | None] = []
    for x1, x2 in zip(boundaries, boundaries[1:], strict=False):
        members: list[Rect] = []
        for box in ink_boxes:
            bx1, by1, bx2, by2 = box
            w, h = bx2 - bx1, by2 - by1
            cx = (bx1 + bx2) / 2
            if (
                x1 <= cx < x2
                and w >= 12 * width / 1405
                and h >= 10
                and not (h >= 0.24 * height and h >= 4 * w and w <= 0.06 * width)
            ):
                members.append(box)
        if sum(box_area(b) for b in members) < 1000 * (width / 1405) ** 2:
            regions.append(None)
            continue
        ymin = min(box[1] for box in members)
        ymax = max(box[3] for box in members)
        min_height = 0.73 * height
        mid = (ymin + ymax) / 2
        y1 = max(top + 25, round(min(ymin - 35, mid - min_height / 2)))
        y2 = min(bottom - 30, round(max(ymax + 35, mid + min_height / 2)))
        if y2 - y1 < min_height:
            if y1 == top + 25:
                y2 = min(bottom - 30, y1 + math.ceil(min_height))
            else:
                y1 = max(top + 25, y2 - math.ceil(min_height))
        regions.append([round(x1), y1, round(x2), y2])
    return regions


def divider_candidates(ink_boxes: list[Rect], board: Rect) -> list[tuple[int, str]]:
    left, top, right, bottom = board
    width, height = right - left, bottom - top
    inner_left = left + round(45 * width / 1405)
    inner_right = right - 12
    lines: list[int] = []
    content: list[tuple[int, int]] = []
    for x1, y1, x2, y2 in ink_boxes:
        w, h = x2 - x1, y2 - y1
        cx = (x1 + x2) / 2
        if (
            h >= 0.24 * height
            and h >= 4 * w
            and w <= 0.06 * width
            and inner_left + 75 < cx < inner_right - 75
        ):
            lines.append(round(cx))
        elif (
            w >= 12 * width / 1405 and h >= 10 and x2 > inner_left and x1 < inner_right
        ):
            content.append((x1, x2))
    lines.sort()
    unique_lines: list[int] = []
    for x in lines:
        if not unique_lines or x - unique_lines[-1] > 70 * width / 1405:
            unique_lines.append(x)

    gaps: list[int] = []
    for a, b in zip(
        [inner_left] + unique_lines, unique_lines + [inner_right], strict=False
    ):
        intervals = sorted(
            (max(a, x1), min(b, x2)) for x1, x2 in content if x2 > a and x1 < b
        )
        merged: list[list[int]] = []
        for x1, x2 in intervals:
            if x2 <= x1:
                continue
            if merged and x1 <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], x2)
            else:
                merged.append([x1, x2])
        for (_, end), (start, _) in zip(merged, merged[1:], strict=False):
            if start - end >= 0.13 * width:
                gaps.append(round((end + start) / 2))
    return [(x, "line") for x in unique_lines] + [(x, "gap") for x in gaps]


@dataclass
class Divider:
    x: int
    missed: int = 0


@dataclass
class Section:
    id: int
    bbox: Rect
    first_frame: int
    last_seen: int
    observed: bool = True


class SectionTracker:
    def __init__(self, board: Rect, fps: float) -> None:
        self.board = board
        self.fps = fps
        self.sample_frames = max(1, round(fps))
        self.dividers: list[Divider] = []
        self.pending: list[tuple[int, int]] = []
        self.sections: list[Section | None] = [None]
        self.next_id = 1
        self.events: list[SectionEvent] = []
        self.last_sample = -self.sample_frames

    def _close(self, section: Section, frame: int, reason: str) -> None:
        self.events.append(
            {
                "event": "end",
                "id": section.id,
                "lecture_frame": frame,
                "last_observed_frame": section.last_seen,
                "reason": reason,
            }
        )

    def _layout(self, boxes: list[Rect]) -> list[int]:
        candidates = divider_candidates(boxes, self.board)
        distance = 45 * (self.board[2] - self.board[0]) / 1405
        matched: set[int] = set()
        unmatched: list[tuple[int, str]] = []
        for x, kind in candidates:
            nearest = min(
                range(len(self.dividers)),
                key=lambda i: abs(self.dividers[i].x - x),
                default=None,
            )
            if (
                nearest is not None
                and nearest not in matched
                and abs(self.dividers[nearest].x - x) <= distance
            ):
                divider = self.dividers[nearest]
                divider.x = round(0.8 * divider.x + 0.2 * x)
                divider.missed = 0
                matched.add(nearest)
            else:
                unmatched.append((x, kind))
        for i, divider in enumerate(self.dividers):
            if i not in matched:
                divider.missed += 1
        self.dividers = [d for d in self.dividers if d.missed <= DIVIDER_GRACE_SECONDS]

        updated_pending: list[tuple[int, int]] = []
        for x, count in self.pending:
            candidate = next(
                ((cx, kind) for cx, kind in unmatched if abs(cx - x) <= distance), None
            )
            if candidate is not None:
                unmatched.remove(candidate)
                updated_pending.append((round(0.7 * x + 0.3 * candidate[0]), count + 1))
        for x, kind in unmatched:
            updated_pending.append((x, 1 if kind == "gap" else 2))
        self.pending = []
        for x, count in updated_pending:
            if count >= 3 and all(abs(d.x - x) > distance for d in self.dividers):
                self.dividers.append(Divider(x))
            elif count < 3:
                self.pending.append((x, count))
        return sorted(d.x for d in self.dividers)

    def update(
        self, frame: int, boxes: list[Rect], *, decoded: bool = True
    ) -> list[SectionRecord]:
        if decoded and frame - self.last_sample >= self.sample_frames:
            self.last_sample = frame
            splits = self._layout(boxes)
            proposals = section_proposals(boxes, self.board, splits)
            if len(proposals) != len(self.sections):
                for section in self.sections:
                    if section is not None:
                        self._close(section, frame, "layout_changed")
                self.sections = [None] * len(proposals)
            for i, proposal in enumerate(proposals):
                section = self.sections[i]
                if proposal is None:
                    if section is not None:
                        section.observed = False
                        if frame - section.last_seen >= EMPTY_GRACE_SECONDS * self.fps:
                            self._close(section, frame, "empty_for_15s")
                            self.sections[i] = None
                    continue
                if section is None:
                    section = Section(self.next_id, proposal, frame, frame)
                    self.next_id += 1
                    self.sections[i] = section
                    self.events.append(
                        {
                            "event": "start",
                            "id": section.id,
                            "lecture_frame": frame,
                            "bbox": proposal,
                        }
                    )
                else:
                    old = section.bbox
                    section.bbox = [
                        proposal[0],
                        round(0.7 * old[1] + 0.3 * proposal[1])
                        if proposal[1] < old[1]
                        else round(0.9 * old[1] + 0.1 * proposal[1]),
                        proposal[2],
                        round(0.7 * old[3] + 0.3 * proposal[3])
                        if proposal[3] > old[3]
                        else round(0.9 * old[3] + 0.1 * proposal[3]),
                    ]
                    section.last_seen = frame
                    section.observed = True
        return [
            {"id": section.id, "bbox": section.bbox, "observed": section.observed}
            for section in self.sections
            if section is not None
        ]

    def finish(self, frame: int) -> None:
        for section in self.sections:
            if section is not None:
                self._close(section, frame, "lecture_end")


class Sections(Stepper[InkRow, SectionsRow]):
    lookahead = 0

    def __init__(self, geometry: BoardGeometry, fps: float) -> None:
        self.tracker = SectionTracker(geometry["board"], fps)
        self.clusters = ActiveClusterTracker(geometry, fps)

    @override
    def tick(self, row: InkRow) -> list[SectionsRow]:
        frame = row["lecture_frame"]
        sections = self.tracker.update(
            frame, row["ink_boxes"], decoded=row["frame_decoded"]
        )
        active, latest = self.clusters.update(frame, row["active_boxes"], sections)
        active_sections, latest_section = active_sections_for(sections, active, latest)
        result: SectionsRow = json.loads(
            json.dumps(
                {
                    "part_frame": row["part_frame"],
                    "lecture_frame": frame,
                    "ink_boxes": row["ink_boxes"],
                    "active_boxes": row["active_boxes"],
                    "sections": sections,
                    "active_clusters": active,
                    "latest_active_cluster_id": latest,
                    "active_sections": active_sections,
                    "latest_active_section_id": latest_section,
                }
            )
        )
        return [result]

    @override
    def finish(self) -> list[SectionsRow]:
        return []
