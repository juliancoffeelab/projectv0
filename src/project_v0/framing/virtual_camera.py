import math
from collections import deque
from collections.abc import Callable
from typing import Literal, override

from ..boxes import Box
from ..records import CropRequest, Decision, FloatBox
from ..stepping import Chain, Sliding, Stepper, Window

TAKES = "requested crops and panels, every frame"
PRODUCES = "the camera crop and panel, every frame"
LOOKAHEAD_SECONDS = 22.0

type Value = list[float]
"""Outward distances `[-x1, -y1, x2, y2]` of a crop, or the two lane widths."""
type Compare = Callable[[Value, Value], bool]
"""`too_big(view, need)` or `cut(old, new)` of two outward-distance values."""
type Move = tuple[Value, Value, int, int]
"""(from, to, first frame, last frame) of a camera move."""
type OverlapKey = Literal["presenter_overlap_fraction", "face_overlap_fraction"]


def never(old: Value, new: Value) -> bool:
    return False


def covers(view: Value, value: Value) -> bool:
    return all(a >= b for a, b in zip(view, value, strict=True))


def hull(values: Window[Value], i: int, j: int) -> Value:
    rows = values.span(max(0, i), min(values.end, j + 1))
    return [max(column) for column in zip(*rows, strict=True)]


class Envelope(Sliding[Value, Value]):
    def __init__(self, radius: int) -> None:
        super().__init__(radius, radius)
        self.radius = radius

    @override
    def step(self, index: int) -> Value:
        values, radius = self.inputs, self.radius
        current = values[index]
        expanded = list(current)
        for j in range(max(0, index - radius), min(values.end, index + radius + 1)):
            t = 1 - abs(j - index) / radius
            weight = t * t * (3 - 2 * t)
            for axis, value in enumerate(values[j]):
                expanded[axis] = max(
                    expanded[axis], current[axis] + weight * (value - current[axis])
                )
        return expanded


class Opening(Sliding[Value, Value]):
    def __init__(self, length: int) -> None:
        super().__init__(length - 1, 0)
        self.length = length
        self.low: Window[Value] = Window()

    @override
    def step(self, index: int) -> Value:
        rows = self.inputs.span(index, index + self.length)
        self.low.append([min(column) for column in zip(*rows, strict=True)])
        lows = self.low.span(max(0, index - self.length + 1), index + 1)
        self.low.drop(index - self.length + 2)
        return [max(column) for column in zip(*lows, strict=True)]


def eased(move: Move, i: int) -> Value:
    old, new, a, b = move
    t = 1.0 if b <= i else (i - a) / (b - a)
    t = t * t * (3 - 2 * t)
    return [x + t * (y - x) for x, y in zip(old, new, strict=True)]


class Shots(Sliding[Value, Value]):
    def __init__(
        self,
        fps: float,
        *,
        look_ahead: float,
        too_big: Compare,
        cut: Compare = never,
        min_shot: float = 3.0,
        tighten_after: float = 2.0,
        speed: float = 600.0,
    ) -> None:
        self.ahead, self.hold = round(fps * look_ahead), round(fps * min_shot)
        self.late = round(fps * tighten_after)
        if self.ahead < self.hold:
            raise ValueError("look_ahead must be at least min_shot")
        super().__init__(self.ahead, self.late)
        self.fps, self.speed = fps, speed
        self.too_big, self.cut = too_big, cut
        self.shot: Value = []
        self.start = 0
        self.move: Move | None = None

    def frames(self, old: Value, new: Value) -> int:
        distance = max(abs(a - b) for a, b in zip(old, new, strict=True))
        return min(
            self.ahead - self.hold, math.ceil(1.5 * distance / self.speed * self.fps)
        )

    @override
    def step(self, index: int) -> Value:
        i, values, n = index, self.inputs, self.inputs.end
        ahead, hold, late = self.ahead, self.hold, self.late
        if i == 0:
            self.shot = values[0]
        if self.move is None:
            shot = self.shot
            j = next(
                (
                    k
                    for k in range(i, min(n, i + ahead + 1))
                    if not covers(shot, values[k])
                ),
                None,
            )
            if j is not None:
                new = hull(values, i, min(i + ahead, j + hold))
                if self.cut(shot, new):
                    if i == j:
                        self.shot, self.start = hull(values, i, i + hold), i
                elif j - i <= self.frames(shot, new):
                    self.move = (shot, new, i, i + min(j - i, self.frames(shot, new)))
            elif i - self.start >= hold and i >= late:
                need = hull(values, i - late, i + ahead)
                if self.too_big(shot, need):
                    if self.cut(shot, need):
                        self.shot, self.start = need, i
                    else:
                        self.move = (shot, need, i, i + self.frames(shot, need))
        if self.move is not None:
            out = eased(self.move, i)
            if i >= self.move[3]:
                self.shot, self.start, self.move = self.move[1], i, None
            return out
        return list(self.shot)


class Calm(Sliding[Value, Value]):
    def __init__(
        self,
        fps: float,
        *,
        look_ahead: float,
        too_big: Compare,
        cut: Compare = never,
        gap: float = 3.0,
        loose_for: float = 2.0,
        min_move: float = 1.0,
        speed: float = 600.0,
        slack: float = 80.0,
    ) -> None:
        self.ahead = round(fps * look_ahead)
        super().__init__(2 * self.ahead, 0)
        self.rest, self.loose_n = round(fps * gap), round(fps * loose_for)
        self.shortest = max(1, round(fps * min_move))
        self.fps, self.speed, self.slack = fps, speed, slack
        self.too_big, self.cut = too_big, cut
        self.view: Value = []
        self.move: Move | None = None
        self.settled, self.loose = 0, 0

    def duration(self, old: Value, new: Value) -> int:
        distance = max(abs(a - b) for a, b in zip(old, new, strict=True))
        return max(self.shortest, math.ceil(1.5 * distance / self.speed * self.fps))

    @override
    def step(self, index: int) -> Value:
        i, values, n, ahead = index, self.inputs, self.inputs.end, self.ahead
        rest, shortest = self.rest, self.shortest
        if i == 0:
            self.view = hull(values, 0, ahead)
        if self.move is None:
            view = self.view
            j = next(
                (
                    k
                    for k in range(i, min(n, i + ahead + 1))
                    if not covers(view, values[k])
                ),
                None,
            )
            need = hull(values, i, i + rest + shortest)
            self.loose = self.loose + 1 if j is None and self.too_big(view, need) else 0
            if j is not None:
                new = [
                    min(v + (self.slack if v > w else 0), limit)
                    for v, w, limit in zip(
                        hull(values, i, j + ahead),
                        view,
                        hull(values, i, i + 2 * ahead),
                        strict=True,
                    )
                ]
                new = [max(a, b) for a, b in zip(new, need, strict=True)]
                if self.cut(view, new):
                    if i == j:
                        self.view, self.settled = new, i
                else:
                    d = self.duration(view, new)
                    if j - i <= d and (i - self.settled >= rest or j - i <= shortest):
                        self.move = (view, new, i, i + max(1, min(d, j - i)))
                    elif j == i:
                        self.move = (view, new, i, i + d)
            elif self.loose >= self.loose_n and i - self.settled >= rest:
                self.move = (view, need, i, i + self.duration(view, need))
                if self.cut(view, need):
                    self.view, self.settled, self.move = need, i, None
        if self.move is not None:
            out = eased(self.move, i)
            if i >= self.move[3]:
                self.view, self.settled, self.move = self.move[1], i, None
                self.loose = 0
            return out
        return list(self.view)


class Larger(Stepper[Value, Value]):
    def __init__(
        self, first: Stepper[Value, Value], second: Stepper[Value, Value]
    ) -> None:
        self.first, self.second = first, second
        self.lookahead = max(first.lookahead, second.lookahead)
        self.a: deque[Value] = deque()
        self.b: deque[Value] = deque()

    @override
    def tick(self, item: Value) -> list[Value]:
        return self.pair(self.first.tick(item), self.second.tick(item))

    @override
    def finish(self) -> list[Value]:
        return self.pair(self.first.finish(), self.second.finish())

    def pair(self, a: list[Value], b: list[Value]) -> list[Value]:
        self.a.extend(a)
        self.b.extend(b)
        out: list[Value] = []
        while self.a and self.b:
            x, y = self.a.popleft(), self.b.popleft()
            out.append([max(p, q) for p, q in zip(x, y, strict=True)])
        return out


def ease(
    method: str,
    fps: float,
    radius: int,
    look_ahead: float,
    too_big: Compare,
    cut: Compare = never,
    slack: float = 80.0,
) -> Stepper[Value, Value]:
    if method == "envelope":
        return Envelope(radius)
    if method == "calm":
        return Chain(
            Opening(round(fps)),
            Calm(fps, look_ahead=look_ahead, too_big=too_big, cut=cut, slack=slack),
        )
    return Larger(
        Chain(
            Opening(round(fps * 3.0)),
            Shots(fps, look_ahead=look_ahead, too_big=too_big, cut=cut),
        ),
        Envelope(radius),
    )


def scale(value: Value) -> float:
    return max((value[0] + value[2]) / 16, (value[1] + value[3]) / 9)


def barely_overlaps(old: Value, new: Value, fraction: float) -> bool:
    w = min(old[2], new[2]) + min(old[0], new[0])
    h = min(old[3], new[3]) + min(old[1], new[1])
    smaller = min((v[0] + v[2]) * (v[1] + v[3]) for v in (old, new))
    return max(0, w) * max(0, h) < fraction * smaller


class VirtualCamera(Stepper[CropRequest, Decision]):
    def __init__(
        self,
        fps: float,
        seconds: float,
        *,
        method: str = "envelope",
        look_ahead: float = 5.0,
        tighten_ratio: float = 1.25,
        cut_overlap: float = 0.3,
    ) -> None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Transition duration must be finite and positive")
        if method not in {"envelope", "shots", "calm"}:
            raise ValueError(f"Unknown smoothing method: {method}")
        if not math.isfinite(look_ahead) or not 3 <= look_ahead <= 10:
            raise ValueError("look_ahead must be within 3-10 seconds")
        radius = max(1, round(fps * seconds))

        def too_big(shot: Value, need: Value) -> bool:
            return scale(shot) >= tighten_ratio * scale(need)

        def cut(old: Value, new: Value) -> bool:
            return barely_overlaps(old, new, cut_overlap)

        def changed(shot: Value, need: Value) -> bool:
            return shot != need

        self.crops = ease(method, fps, radius, look_ahead, too_big, cut)
        self.lanes = ease(method, fps, radius, look_ahead, changed, slack=0.0)
        self.lookahead = self.crops.lookahead + self.lanes.lookahead
        self.requests: deque[CropRequest] = deque()
        self.eased: deque[tuple[CropRequest, FloatBox]] = deque()

    @override
    def tick(self, item: CropRequest) -> list[Decision]:
        self.requests.append(item)
        crop = item["crop"]
        bounds = self.crops.tick([-crop[0], -crop[1], crop[2], crop[3]])
        return self.decide(self.ease_rows(bounds))

    @override
    def finish(self) -> list[Decision]:
        lanes = self.ease_rows(self.crops.finish())
        return self.decide(lanes + self.lanes.finish())

    def ease_rows(self, boxes: list[Value]) -> list[Value]:
        lanes: list[Value] = []
        for bounds in boxes:
            request = self.requests.popleft()
            crop: Box = (
                -math.ceil(bounds[0]),
                -math.ceil(bounds[1]),
                math.ceil(bounds[2]),
                math.ceil(bounds[3]),
            )
            row: CropRequest = {**request, "crop": crop}
            face = row["face"]
            shown = row.get("panel_head") or face
            if (
                row["panel"]
                and shown is not None
                and (
                    crop[0] <= shown[0]
                    and crop[1] <= shown[1]
                    and crop[2] >= shown[2]
                    and crop[3] >= shown[3]
                )
            ):
                row["panel"] = False
                row["panel_side"] = None
                row["panel_head"] = None
                row["presenter_visibility"] = "face in main crop"
            overlaps: list[tuple[OverlapKey, Box | None]] = [
                ("presenter_overlap_fraction", row["presenter"]),
                ("face_overlap_fraction", face),
            ]
            for key, box in overlaps:
                if box is None:
                    row[key] = None
                else:
                    overlap = max(0, min(crop[2], box[2]) - max(crop[0], box[0])) * max(
                        0, min(crop[3], box[3]) - max(crop[1], box[1])
                    )
                    row[key] = overlap / ((box[2] - box[0]) * (box[3] - box[1]))
            self.eased.append((row, request["crop"]))
            lanes += self.lanes.tick(
                [
                    256.0 if row["panel"] and row["panel_side"] == side else 0.0
                    for side in ("left", "right")
                ]
            )
        return lanes

    def decide(self, lanes: list[Value]) -> list[Decision]:
        decisions: list[Decision] = []
        for spaces in lanes:
            row, requested = self.eased.popleft()
            made = decision(row, requested, [math.ceil(space) for space in spaces])
            decisions.append(made)
            if not made["panel"]:
                continue
            assert made["panel_side"] is not None, (
                "the crop planner sets panel_side whenever panel is true and every "
                "reset here clears both; None means a request showed a panel with no side"
            )
            side = {"left": 0, "right": 1}[made["panel_side"]]
            if made["panel_spaces"][side] < 256:
                made["panel"] = False
                made["panel_side"] = None
                made["panel_head"] = None
                made["presenter_visibility"] = "brief square skipped"
        return decisions


def decision(request: CropRequest, requested: FloatBox, spaces: list[int]) -> Decision:
    return {**request, "requested_crop": requested, "panel_spaces": spaces}
