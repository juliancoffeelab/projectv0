from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, override

import cv2
import numpy as np
from numpy.typing import NDArray

from project_v0.boxes import Box, clip_box

from ..calibration import HeadSizes
from ..records import (
    BodyBox,
    Detection,
    DetectorSample,
    Face,
    FloatRect,
    HandPoint,
    PresenterRow,
)
from ..stepping import Pairs, Sliding, Stepper, Window

if TYPE_CHECKING:
    from cv2.typing import MatLike

TAKES = "detector samples (masks, bodies, heads, hands) every stride-th frame"
PRODUCES = "per-frame guide mask, body and head boxes, hand points, face square"
LOOKAHEAD_SECONDS = 0.2

type Centre = NDArray[np.float64]
"""`[x, y]` centroid of a person mask, mask pixels."""


class Span[T](NamedTuple):
    sample: T
    following: T | None
    t: float


class Samples[T](Stepper[T | None, Span[T]]):
    def __init__(self, stride: int) -> None:
        self.stride = stride
        self.lookahead = stride - 1
        self.samples: Window[T] = Window()
        self.frames = 0
        self.next = 0

    @override
    def tick(self, item: T | None) -> list[Span[T]]:
        assert (item is not None) == (self.frames % self.stride == 0), (
            "the caller gives a sample on exactly the stride-th frames; a "
            "mismatch means its stride and this one differ"
        )
        if item is not None:
            self.samples.append(item)
        self.frames += 1
        return self.emit(self.frames - self.stride)

    @override
    def finish(self) -> list[Span[T]]:
        return self.emit(self.frames - 1)

    def emit(self, last: int) -> list[Span[T]]:
        out: list[Span[T]] = []
        while self.next <= last:
            a, r = divmod(self.next, self.stride)
            following = self.samples[a + 1] if r and a + 1 < self.samples.end else None
            out.append(Span(self.samples[a], following, r / self.stride))
            self.next += 1
            self.samples.drop(self.next // self.stride)
        return out


def box_at[S, B: (BodyBox, Detection)](
    span: Span[S], pick: Callable[[S], B | None]
) -> B | None:
    sample = pick(span.sample)
    if span.following is None:
        return sample
    t, b = span.t, pick(span.following)
    if sample is None or b is None:
        return sample if t < 0.5 else b
    box: FloatRect = [
        x * (1 - t) + y * t for x, y in zip(sample["box"], b["box"], strict=True)
    ]
    return {**(sample if t < 0.5 else b), "box": box}


def hands_at(span: Span[DetectorSample]) -> list[tuple[int, int]]:
    hands = span.sample.hands
    if span.following is None:
        return [(round(x), round(y)) for x, y, _ in hands]
    following = span.following.hands

    def distance_from(x: float) -> Callable[[HandPoint], float]:
        return lambda p: abs(p[0] - x)

    t, points = span.t, []
    for x, y, _ in hands:
        if following:
            bx, by, _ = min(following, key=distance_from(x))
            points.append((x + (bx - x) * t, y + (by - y) * t))
        elif t < 0.5:
            points.append((x, y))
    return [(round(x), round(y)) for x, y in points]


def centroid(mask: NDArray[np.uint8]) -> Centre | None:
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()]) if len(xs) else None


class Guide(NamedTuple):
    packed: NDArray[np.uint8]
    shape: tuple[int, int]
    shift: tuple[float, float] | None

    def render(self, size: tuple[int, int]) -> MatLike:
        shape = self.shape
        mask: MatLike = np.unpackbits(self.packed)[: shape[0] * shape[1]].reshape(shape)
        if self.shift is not None:
            dx, dy = self.shift
            move = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
            mask = cv2.warpAffine(mask, move, shape[::-1], flags=cv2.INTER_NEAREST)
        mask = cv2.resize(mask * 255, size, interpolation=cv2.INTER_LINEAR)
        return cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]


def guide_at(span: Span[DetectorSample]) -> Guide:
    following, t = span.following, span.t
    near = following if following is not None and t >= 0.5 else span.sample
    shift: tuple[float, float] | None = None
    if (
        following is not None
        and (start := span.sample.centre) is not None
        and (end := following.centre) is not None
    ):
        dx, dy = start * (1 - t) + end * t - (end if near is following else start)
        shift = (float(dx), float(dy))
    return Guide(near.mask, near.shape, shift)


class FaceInput(NamedTuple):
    head: Detection | None
    size: float | None


class Faces(Sliding[FaceInput, Face | None]):
    def __init__(
        self,
        fps: float,
        width: int,
        height: int,
        display_width: int,
        padding: float = 1.25,
    ) -> None:
        self.radius = max(1, round(fps * 0.2))
        super().__init__(self.radius, self.radius)
        self.fps, self.width, self.height = fps, width, height
        self.display_width, self.padding = display_width, padding
        self.sigma = max(1.0, fps * 0.075)
        self.last_seen = -math.inf

    @override
    def step(self, index: int) -> Face | None:
        inputs, width, height = self.inputs, self.width, self.height
        sw, sh = self.display_width, height
        head = inputs[index].head
        if head is not None:
            self.last_seen = index
        size = inputs[index].size
        if size is None:
            return None
        side = size * self.padding
        if index - self.last_seen > self.fps * 0.25:
            return None
        nearby: list[tuple[int, Detection]] = []
        for j in range(
            max(0, index - self.radius), min(inputs.end, index + self.radius + 1)
        ):
            seen = inputs[j].head
            if seen is not None:
                nearby.append((j, seen))
        if not nearby:
            return None
        weights = np.array(
            [math.exp(-0.5 * ((j - index) / self.sigma) ** 2) for j, _ in nearby]
        )
        centers = np.array(
            [
                [
                    (seen["box"][0] + seen["box"][2]) / 2,
                    (seen["box"][1] + seen["box"][3]) / 2,
                ]
                for _, seen in nearby
            ]
        )
        x, y = np.average(centers, axis=0, weights=weights)
        if (
            x - side / 2 < 0
            or x + side / 2 > sw
            or y - side / 2 < 0
            or y + side / 2 > sh
        ):
            return None
        box: Box = clip_box(
            (
                (x - side / 2) * width / sw,
                (y - side / 2) * height / sh,
                (x + side / 2) * width / sw,
                (y + side / 2) * height / sh,
            ),
            width,
            height,
        )
        face: Face = {
            "box": box,
            "observed": head is not None,
            "points": [],
            "side_prediction_pixels": side,
        }
        face["detection"] = head
        if head is None:
            return face
        display_width = self.display_width
        x1, y1, x2, y2 = head["box"]
        side = max(side, x2 - x1, y2 - y1)
        x = (box[0] + box[2]) / 2 * display_width / width
        y = (box[1] + box[3]) / 2
        x = min(max(x, x2 - side / 2), x1 + side / 2)
        y = min(max(y, y2 - side / 2), y1 + side / 2)
        if (
            x - side / 2 < 0
            or x + side / 2 > display_width
            or y - side / 2 < 0
            or y + side / 2 > height
        ):
            return None
        face["box"] = clip_box(
            (
                (x - side / 2) * width / display_width,
                y - side / 2,
                (x + side / 2) * width / display_width,
                y + side / 2,
            ),
            width,
            height,
        )
        return face


class PresenterInput(NamedTuple):
    body: BodyBox | None
    head: Detection | None


class Person(NamedTuple):
    row: PresenterRow
    envelope: FloatRect | None
    face: FaceInput


class People(Stepper[PresenterInput, Person]):
    lookahead = 0

    def __init__(self, size: tuple[int, int], display_width: int, early: int) -> None:
        self.width, self.height = size
        self.display_width = display_width
        self.sizes = HeadSizes(early)
        self.pending: deque[PresenterInput] = deque()
        self.frame = 0

    @override
    def tick(self, item: PresenterInput) -> list[Person]:
        self.pending.append(item)
        return self.sized(self.sizes.tick(item.head))

    @override
    def finish(self) -> list[Person]:
        return self.sized(self.sizes.finish())

    def sized(self, sizes: list[float | None]) -> list[Person]:
        out: list[Person] = []
        for side in sizes:
            body, raw = self.pending.popleft()
            row, envelope = self.observe(body, raw, side)
            out.append(Person(row, envelope, FaceInput(raw, side)))
        return out

    def observe(
        self, body: BodyBox | None, raw: Detection | None, side: float | None
    ) -> tuple[PresenterRow, FloatRect | None]:
        index = self.frame
        self.frame += 1
        box = body["box"] if body is not None else None
        row: PresenterRow = {"frame": index, "body": box}
        if raw is not None:
            fx, fy = 1920 / self.display_width, 1080 / self.height
            x1, y1, x2, y2 = raw["box"]
            row["head"] = [x1 * fx, y1 * fy, x2 * fx, y2 * fy]
        head = side * 1080 / self.height if side is not None else 150.0
        pad = 0.15 * head
        if box is None:
            return row, None
        return row, [
            max(0, box[0] - pad),
            max(0, box[1] - pad),
            min(1920, box[2] + pad),
            min(1080, box[3] + pad),
        ]


class PresenterObservation(NamedTuple):
    row: PresenterRow
    face: Face | None


class Presenter(Stepper[PresenterInput, PresenterObservation]):
    def __init__(
        self, fps: float, size: tuple[int, int], display_width: int, early: int
    ) -> None:
        self.people = People(size, display_width, early)
        self.faces = Faces(fps, size[0], size[1], display_width)
        self.lookahead = self.people.lookahead + self.faces.lookahead
        self.pairs: Pairs[PresenterRow, Face | None] = Pairs()

    @override
    def tick(self, item: PresenterInput) -> list[PresenterObservation]:
        return self.paired(self.people.tick(item), finish=False)

    @override
    def finish(self) -> list[PresenterObservation]:
        return self.paired(self.people.finish(), finish=True)

    def paired(
        self, people: list[Person], *, finish: bool
    ) -> list[PresenterObservation]:
        faces: list[Face | None] = []
        for person in people:
            faces += self.faces.tick(person.face)
        if finish:
            faces += self.faces.finish()
        matched = self.pairs.add([p.row for p in people], faces)
        return [PresenterObservation(row, face) for row, face in matched]
