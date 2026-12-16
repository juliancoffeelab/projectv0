from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, NamedTuple, ReadOnly, TypedDict, overload, override

from ..boxes import clip_box
from ..records import (
    Box,
    ConfirmedRow,
    CropRequest,
    Detection,
    Face,
    FloatBox,
    FloatRect,
    PresenterRow,
    Rect,
    SectionsRow,
)
from ..stepping import Stepper

TAKES = "board sections and active region, presenter boxes and face squares, per frame"
PRODUCES = "a requested crop, panel and face per frame"
LOOKAHEAD_SECONDS = 0.0

TRAIL_SECONDS = 90.0
TRAIL_SNAP = 150.0

type InkKey = tuple[int | None, FloatBox, Box]
"""(section id, section box, accepted ink box) of `remember_ink`."""
type TrailEntry = tuple[float, int | None, FloatBox, Box]
"""(last seen seconds, section id, section box, ink box) of `trail_hull`."""


class PoseLookup(TypedDict, total=False):
    body: ReadOnly[FloatRect | None]
    head: ReadOnly[FloatRect]


class FaceLookup(TypedDict, total=False):
    box: ReadOnly[Box]
    observed: ReadOnly[bool]
    points: ReadOnly[list[list[float]]]
    detection: ReadOnly[Detection | None]


@overload
def rectangle(value: None, width: int, height: int) -> None: ...
@overload
def rectangle(value: Rect, width: int, height: int) -> Box: ...
def rectangle(value: Rect | None, width: int, height: int) -> Box | None:
    if value is None:
        return None
    if len(value) != 4 or not all(math.isfinite(float(x)) for x in value):
        raise ValueError("Invalid annotation rectangle")
    x1, y1, x2, y2 = value
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Annotation outside source geometry: {value}")
    return clip_box(tuple(value), width, height)


def intersection_fraction(crop: FloatBox, person: FloatBox) -> float:
    overlap = max(0, min(crop[2], person[2]) - max(crop[0], person[0])) * max(
        0, min(crop[3], person[3]) - max(crop[1], person[1])
    )
    return overlap / ((person[2] - person[0]) * (person[3] - person[1]))


def active_section(row: SectionsRow, width: int, height: int) -> Box | None:
    selected = row["latest_active_section_id"]
    if selected is None:
        return None
    matches = [
        section for section in row["active_sections"] if section["id"] == selected
    ]
    if len(matches) > 1:
        raise ValueError("Duplicate active section ID")
    return rectangle(matches[0]["bbox"], width, height) if matches else None


class PanelGate:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay: float = delay
        self.outside_since: float | None = None
        self.visible: bool = False

    def update(self, seconds: float, overlap: float | None, active: bool) -> bool:
        if not active or overlap is None or overlap > 0.0:
            self.visible, self.outside_since = False, None
        elif overlap == 0.0:
            if self.outside_since is None:
                self.outside_since = seconds
            if seconds - self.outside_since >= self.delay:
                self.visible = True
        elif not self.visible:
            self.outside_since = None
        return self.visible


class PresenterAbsence:
    def __init__(self, delay: float) -> None:
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("Presenter absence delay must be finite and nonnegative")
        self.delay: float = delay
        self.missing_since: float | None = None

    def update(self, seconds: float, observed: bool) -> bool:
        if observed:
            self.missing_since = None
            return False
        if self.missing_since is None:
            self.missing_since = seconds
        return seconds - self.missing_since >= self.delay


def union(a: FloatBox, b: FloatBox) -> FloatBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def fit_view(box: FloatBox, bounds: FloatBox, aspect: float = 16 / 9) -> FloatBox:
    w = max(box[2] - box[0], (box[3] - box[1]) * aspect)
    w = min(w, bounds[2] - bounds[0], (bounds[3] - bounds[1]) * aspect)
    h = w / aspect
    cx = min(max((box[0] + box[2]) / 2, bounds[0] + w / 2), bounds[2] - w / 2)
    cy = min(max((box[1] + box[3]) / 2, bounds[1] + h / 2), bounds[3] - h / 2)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def square_around(box: FloatBox, width: int, height: int) -> FloatBox:
    side = min(max(box[2] - box[0], box[3] - box[1]), width, height)
    cx = min(max((box[0] + box[2]) / 2, side / 2), width - side / 2)
    cy = min(max((box[1] + box[3]) / 2, side / 2), height - side / 2)
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def ensure_presenter_visible(
    crop: FloatBox,
    head: Box | None,
    panel: bool,
    width: int,
    height: int,
    *,
    board: FloatBox | None = None,
    face: bool = True,
    rule: str = "board",
) -> tuple[FloatBox, bool, str]:
    if rule not in ("board", "panel"):
        raise ValueError(f"Unknown head rule: {rule}")
    if head is None:
        return (0, 0, width, height), False, "full source fallback"
    if (
        crop[0] <= head[0]
        and crop[1] <= head[1]
        and crop[2] >= head[2]
        and crop[3] >= head[3]
    ):
        return crop, False, "face in main crop"
    board = board or (0, 0, width, height)
    if rule == "board":
        if face and panel and intersection_fraction(crop, head) == 0:
            return crop, True, "face in square"
        return union(board, head), False, "board widened to head"
    if intersection_fraction(crop, head) == 0:
        if panel:
            return crop, True, "face in square"
        return union(board, head), False, "board widened to head"
    return (
        fit_view(union(crop, head), union(board, head)),
        False,
        "crop widened to head",
    )


def remember_ink(
    recent: dict[InkKey, float],
    row: SectionsRow,
    region: FloatBox | None,
    seconds: float,
    trail_seconds: float,
    width: int,
    height: int,
) -> None:
    if region is not None:
        for box in row["active_boxes"]:
            key = (
                row["latest_active_section_id"],
                region,
                rectangle(box, width, height),
            )
            recent.pop(key, None)
            recent[key] = seconds
    while recent and seconds - next(iter(recent.values())) > trail_seconds:
        del recent[next(iter(recent))]


def trail_hull(
    recent: list[TrailEntry], ink: Sequence[Box] = (), snap: float = 0.0
) -> tuple[FloatBox, list[Box], list[Box], FloatBox]:
    _, latest, section, _ = recent[-1]
    trail = [box for _, sid, _, box in recent if sid == latest]
    hull = union(trail[0], trail[0])
    for box in trail:
        hull = union(hull, box)
    inside = [
        b
        for b in ink
        if b[0] >= section[0]
        and b[1] >= section[1]
        and b[2] <= section[2]
        and b[3] <= section[3]
        and (b[2] - b[0]) * (b[3] - b[1])
        < 0.25 * (section[2] - section[0]) * (section[3] - section[1])
    ]
    snapped: list[Box] = []
    grown = True
    while snap and grown:
        near = [
            b
            for b in inside
            if b[0] - snap < hull[2]
            and hull[0] < b[2] + snap
            and b[1] - snap < hull[3]
            and hull[1] < b[3] + snap
            and union(hull, b) != hull
        ]
        grown = bool(near)
        for b in near:
            hull = union(hull, b)
            snapped.append(b)
    return section, trail, snapped, hull


def trailing_target(
    recent: list[TrailEntry],
    board: FloatBox,
    *,
    margin: float,
    min_width: float,
    ink: Sequence[Box] = (),
    snap: float = 0.0,
    aspect: float = 16 / 9,
) -> FloatBox:
    if not recent:
        return board
    section, _, _, hull = trail_hull(recent, ink, snap)
    boxes = [hull]
    x1 = max(section[0], min(b[0] for b in boxes) - margin)
    y1 = max(section[1], min(b[1] for b in boxes) - margin)
    x2 = min(section[2], max(b[2] for b in boxes) + margin)
    y2 = min(section[3], max(b[3] for b in boxes) + margin)
    w = max(x2 - x1, (y2 - y1) * aspect, min_width)
    h = w / aspect
    bw, bh = board[2] - board[0], board[3] - board[1]
    w, h = min(w, bw), min(h, bh)
    cx = min(max((x1 + x2) / 2, board[0] + w / 2), board[2] - w / 2)
    cy = min(max((y1 + y2) / 2, board[1] + h / 2), board[3] - h / 2)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


class PlannerInput(NamedTuple):
    row: ConfirmedRow
    pose: PresenterRow | None
    face: Face | None


class CropPlanner(Stepper[PlannerInput, CropRequest]):
    lookahead = 0

    def __init__(
        self,
        *,
        board: Box,
        width: int,
        height: int,
        presenter_size: list[int],
        fps: float,
        offset: int = 0,
        presenter_absence_seconds: float = 0.0,
        head_source: str = "openpose",
        head_rule: str = "board",
        trail_seconds: float | None = TRAIL_SECONDS,
        trail_margin: float = 60.0,
        trail_min_width: float = 0.4,
        trail_snap: float = TRAIL_SNAP,
    ) -> None:
        self.pose_width, self.pose_height = presenter_size
        if self.pose_width <= 0 or self.pose_height <= 0:
            raise ValueError("Presenter coordinate dimensions must be positive")
        self.board, self.width, self.height = board, width, height
        self.fps, self.offset, self.head_source = fps, offset, head_source
        self.head_rule, self.trail_seconds = head_rule, trail_seconds
        self.trail_margin, self.trail_min_width = trail_margin, trail_min_width
        self.trail_snap = trail_snap
        self.gate = PanelGate()
        self.absence = PresenterAbsence(presenter_absence_seconds)
        self.previous_panel = False
        self.panel_side: Literal["left", "right"] = "right"
        self.recent: dict[InkKey, float] = {}
        self.ink_raw: list[Rect] = []
        self.ink: list[Box] = []
        self.index = 0

    @override
    def finish(self) -> list[CropRequest]:
        return []

    @override
    def tick(self, item: PlannerInput) -> list[CropRequest]:
        width, height, board = self.width, self.height, self.board
        pose_width, pose_height = self.pose_width, self.pose_height
        head_rule, recent = self.head_rule, self.recent
        index, offset = self.index, self.offset
        self.index += 1
        seconds = index / self.fps
        row = item.row
        if row["lecture_frame"] != index + offset:
            raise ValueError("Inconsistent part/lecture timeline")
        region: FloatBox | None = active_section(row, width, height)
        section_id = row["latest_active_section_id"] if region else None
        active = region is not None
        if self.trail_seconds is not None:
            remember_ink(
                recent, row, region, seconds, self.trail_seconds, width, height
            )
            if row.get("ink_boxes", []) != self.ink_raw:
                self.ink_raw = row.get("ink_boxes", [])
                self.ink = [rectangle(b, width, height) for b in self.ink_raw]
            region = trailing_target(
                [(t, *key) for key, t in recent.items()],
                board,
                margin=self.trail_margin,
                min_width=self.trail_min_width * width,
                ink=self.ink,
                snap=self.trail_snap,
            )
            if head_rule == "panel":
                active = bool(recent)
        pose: PoseLookup = item.pose if item.pose is not None else {}
        raw_person = pose.get("body")
        person: Box | None
        silhouette_top: Box | None
        person = silhouette_top = None
        if raw_person is not None:
            if len(raw_person) != 4 or not all(math.isfinite(x) for x in raw_person):
                raise ValueError("Invalid presenter box")
            scaled = tuple(
                x * (width / pose_width if j % 2 == 0 else height / pose_height)
                for j, x in enumerate(raw_person)
            )
            if (
                scaled[0] < scaled[2]
                and scaled[1] < scaled[3]
                and scaled[2] > 0
                and scaled[3] > 0
                and scaled[0] < width
                and scaled[1] < height
            ):
                px1, py1, px2, py2 = scaled
                silhouette_top = clip_box(
                    (px1, py1, px2, py1 + 0.2 * (py2 - py1)), width, height
                )
                person = clip_box(
                    (
                        px1 - (px2 - px1) * 0.05,
                        py1 - (py2 - py1) * 0.4,
                        px2 + (px2 - px1) * 0.05,
                        py2,
                    ),
                    width,
                    height,
                )
        face_row: FaceLookup = item.face if item.face is not None else {}
        face = face_row.get("box")
        presenter_absent = self.absence.update(
            seconds,
            person is not None or face_row.get("observed", False),
        )
        crop = target = region if region is not None else board
        head: Box | None = face
        if head is None and pose.get("head") is not None:
            head = clip_box(
                tuple(
                    x * (width / pose_width if j % 2 == 0 else height / pose_height)
                    for j, x in enumerate(pose["head"])
                ),
                width,
                height,
            )
        head = head if head is not None else silhouette_top
        gate_box = head if head_rule == "panel" else face
        head_overlap = intersection_fraction(crop, gate_box) if gate_box else None
        panel = self.gate.update(seconds, head_overlap, active and not presenter_absent)
        if presenter_absent:
            panel, visibility, crop = False, "presenter absent", board
        else:
            crop, panel, visibility = ensure_presenter_visible(
                crop,
                head,
                panel,
                width,
                height,
                board=board,
                face=face is not None,
                rule=head_rule,
            )
        overlap = intersection_fraction(crop, person) if person else None
        face_overlap = intersection_fraction(crop, face) if face else None
        panel_head: FloatBox | None = None
        if panel and head_rule == "panel":
            assert head is not None, (
                "ensure_presenter_visible returns panel=False when head is None; "
                "None here means it showed a panel with no head to put in it"
            )
            panel_head = square_around(head, width, height)
        side_box = head if head_rule == "panel" else face
        if panel and not self.previous_panel and side_box is not None:
            self.panel_side = (
                "left" if side_box[0] + side_box[2] < crop[0] + crop[2] else "right"
            )
        self.previous_panel = panel
        return [
            {
                "source_frame": index,
                "lecture_frame": index + offset,
                "seconds": seconds,
                "crop": crop,
                "presenter": person,
                "presenter_presumed_absent": presenter_absent,
                "board_target": target,
                "presenter_visibility": visibility,
                "presenter_overlap_fraction": overlap,
                "panel": panel,
                "panel_side": self.panel_side if panel else None,
                "face": face,
                "panel_head": panel_head,
                "face_points": face_row.get("points", []),
                "face_observed": face_row.get("observed", False),
                "head_detection": face_row.get("detection"),
                "head_source": self.head_source,
                "face_overlap_fraction": face_overlap,
                "active_region": region,
                "active_section_id": section_id,
            }
        ]
