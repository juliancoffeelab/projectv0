from __future__ import annotations

from typing import NamedTuple, override

import cv2
from cv2.typing import MatLike

from ..perception.interpolation import Guide
from ..perception.presenter_mask import PresenterMask
from ..records import Image, InkRow, Mask, Rect
from ..stepping import Sliding, Stepper
from .ink_extraction import morphological_cc_boxes, visible_boxes
from .writing_activity import WritingActivity

TAKES = (
    "full and small frames where `Keep` keeps them, guide masks and hand points, "
    "every frame"
)
PRODUCES = "presenter mask, ink boxes and active-ink boxes, every frame"
LOOKAHEAD_SECONDS = 8.0

SMALL = 0.2
ACTIVITY_SECONDS = 1.0


class Schedule:
    def __init__(self, fps: float, every: float) -> None:
        self.fps, self.every = fps, every
        self.last: float | None = None
        self.upto = -1
        self.due: set[int] = set()
        self.floor = 0

    def __call__(self, index: int) -> bool:
        assert index >= self.floor, (
            "due() is asked only about frames forget() kept; an earlier frame "
            "means the caller and its forget() bound disagree"
        )
        while self.upto < index:
            self.upto += 1
            if self.last is None or self.upto / self.fps - self.last >= self.every:
                self.due.add(self.upto)
                self.last = self.upto / self.fps
        return index in self.due

    def forget(self, before: int) -> None:
        self.floor = max(self.floor, before)
        self.due = {i for i in self.due if i >= before}


class InkTiming(NamedTuple):
    period: int
    starts: tuple[int, int, int]


def ink_timing(fps: float) -> InkTiming:
    return InkTiming(max(1, round(fps / 3)), (0, round(4 * fps), round(8 * fps)))


class Keep:
    def __init__(self, fps: float) -> None:
        self.timing = ink_timing(fps)
        self.due = Schedule(fps, ACTIVITY_SECONDS)

    def __call__(self, index: int) -> tuple[bool, bool]:
        period, starts = self.timing
        sample = any(index >= s and self.due(index - s) for s in starts)
        self.due.forget(index - starts[2])
        return index % period == 0 or sample, index % 2 == 0 or sample


class InkInput(NamedTuple):
    full: Image | None
    small: MatLike | None
    guide: Guide
    hands: list[tuple[int, int]]


class Presenter(NamedTuple):
    frame: int
    small: MatLike


class InkFrame(NamedTuple):
    item: InkInput
    presenter: Presenter
    ink_boxes: list[Rect]


class InkPart(Stepper[InkInput, InkFrame]):
    lookahead = 0

    def __init__(self, segment: PresenterMask, board: Mask, fps: float) -> None:
        self.segment, self.board = segment, board
        self.period = ink_timing(fps).period
        self.due = Schedule(fps, ACTIVITY_SECONDS)
        self.margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.last_ink: list[Rect] = []
        self.presenter: tuple[Presenter, MatLike] | None = None
        self.last_visible_ink: list[Rect] = []
        self.frame = 0

    @override
    def tick(self, item: InkInput) -> list[InkFrame]:
        index = self.frame
        self.frame += 1
        is_due = self.due(index)
        self.due.forget(index)
        if index % 2 == 0 or is_due:
            small = small_presenter(self.segment, item)
            self.presenter = Presenter(index, small), self.segment.expand(small)
        assert self.presenter is not None, (
            "frame 0 is even, so the first tick makes the mask"
        )
        presenter, present = self.presenter
        ink_changed = index % self.period == 0
        if ink_changed:
            assert item.full is not None, (
                "Keep stores the full frame of every period-th frame; None "
                "means Keep and this pass use different periods"
            )
            visible = cv2.bitwise_and(
                self.board, cv2.bitwise_not(cv2.dilate(present, self.margin))
            )
            self.last_ink = [
                box["bbox"] for box in morphological_cc_boxes(item.full, visible)
            ]
        if presenter.frame == index or ink_changed:
            self.last_visible_ink = visible_boxes(self.last_ink, present)
        return [InkFrame(item, presenter, self.last_visible_ink)]

    @override
    def finish(self) -> list[InkFrame]:
        return []


def small_presenter(segment: PresenterMask, item: InkInput) -> MatLike:
    assert item.small is not None, (
        "Keep stores the small frame of even and sampled frames and of those "
        "4 s and 8 s after a sample, the frames whose mask is made; None means "
        "Keep and this pass disagree about which frames are stored"
    )
    return segment.segment_small(item.small, guide=item.guide.render(segment.size))


class Activity(Sliding[InkFrame, InkRow]):
    def __init__(self, segment: PresenterMask, board: Mask, fps: float) -> None:
        self.timing = ink_timing(fps)
        super().__init__(self.timing.starts[2], 0)
        self.segment, self.fps = segment, fps
        self.active = WritingActivity(board, active_seconds=10, presenter_erosion=6)
        assert self.active.sample_seconds == ACTIVITY_SECONDS, (
            "Keep samples on ACTIVITY_SECONDS; WritingActivity must sample alike"
        )
        self.due = Schedule(fps, ACTIVITY_SECONDS)
        self.last_active_boxes: list[Rect] = []
        self.boxes_presenter = -1

    def ahead(self, index: int) -> tuple[Image | None, MatLike | None]:
        later = self.inputs.get(index)
        if later is None:
            return None, None
        small = (
            later.presenter.small
            if later.presenter.frame == index
            else small_presenter(self.segment, later.item)
        )
        return later.item.full, self.segment.expand(small)

    @override
    def step(self, index: int) -> InkRow:
        fps, active, starts = self.fps, self.active, self.timing.starts
        is_due = self.due(index)
        self.due.forget(index)
        if is_due != (
            not active.history
            or index / fps - active.history[-1][0] >= active.sample_seconds
        ):
            raise AssertionError("Activity sample schedule mismatch")
        current = self.inputs[index]
        seconds = index / fps
        if is_due:
            present = self.segment.expand(current.presenter.small)
            frame = current.item.full
            assert frame is not None, (
                "Keep stores the full frame of every sampled frame; None "
                "means Keep and this pass disagree about which frames are sampled"
            )
            self.last_active_boxes = active.update(
                frame,
                seconds,
                present,
                current.item.hands,
                *self.ahead(index + starts[1]),
                *self.ahead(index + starts[2]),
            )
        elif active.active_roi is None:
            self.last_active_boxes = []
        elif current.presenter.frame != self.boxes_presenter:
            present = self.segment.expand(current.presenter.small)
            self.last_active_boxes = active.boxes_for(present)
        self.boxes_presenter = current.presenter.frame
        return {
            "part_frame": index,
            "lecture_frame": index,
            "source_seconds": seconds,
            "frame_decoded": True,
            "pose_available": True,
            "ink_boxes": current.ink_boxes,
            "active_boxes": self.last_active_boxes,
        }
