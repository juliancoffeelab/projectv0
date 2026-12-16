from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from cv2.typing import MatLike

from ..records import Box, Image, Mask, Rect
from .ink_extraction import BLACKHAT_KERNEL

TAKES = (
    "frame, presenter mask and hand points now; frames and masks +4 s and +8 s ahead"
)
PRODUCES = "active-ink boxes (new writing of the last 10 s), every frame"
LOOKAHEAD_SECONDS = 8.0


@dataclass
class ActiveInkResult:
    added_mask: MatLike
    hand_added_mask: MatLike
    active_mask: MatLike
    boxes: list[Box]
    raw_added_mask: MatLike


PRIOR_INK_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
CONFIRM_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
REGION_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 9))


def stroke_strength(frame: Image) -> tuple[MatLike, MatLike]:
    light = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 0]
    blackhat = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, BLACKHAT_KERNEL)
    return light, blackhat


def comparison_masks(
    earlier: Image,
    later: Image,
    board_mask: MatLike,
    earlier_occlusion: MatLike | None = None,
    later_occlusion: MatLike | None = None,
    *,
    raw_threshold: int = 16,
    stroke_threshold: int = 18,
    stroke_gain: int = 12,
    darkening: int = 8,
) -> tuple[Mask, Mask]:
    before_l, before_s = stroke_strength(earlier)
    after_l, after_s = stroke_strength(later)
    valid = board_mask != 0
    if earlier_occlusion is not None:
        valid &= earlier_occlusion == 0
    if later_occlusion is not None:
        valid &= later_occlusion == 0
    luminance_loss = before_l.astype(np.int16) - after_l.astype(np.int16)
    contrast_gain = after_s.astype(np.int16) - before_s.astype(np.int16)
    raw = valid & (luminance_loss >= raw_threshold)
    prior_ink = (
        cv2.dilate(
            np.asarray(before_s >= 12, dtype=np.uint8),
            PRIOR_INK_KERNEL,
        )
        != 0
    )
    strokes = (
        valid
        & ~prior_ink
        & (after_s >= stroke_threshold)
        & (contrast_gain >= stroke_gain)
        & (luminance_loss >= darkening)
    )
    return np.asarray(raw, dtype=np.uint8) * 255, np.asarray(
        strokes, dtype=np.uint8
    ) * 255


def region_boxes(mask: MatLike, *, min_pixels: int = 8) -> list[Box]:
    grouped = cv2.dilate(mask, REGION_KERNEL)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
    boxes: list[Box] = []
    for label in range(1, count):
        x, y, w, h, _ = stats[label]
        x1, y1 = max(0, x - 11), max(0, y - 4)
        x2, y2 = min(mask.shape[1], x + w + 11), min(mask.shape[0], y + h + 4)
        if w < 8 or h < 5 or cv2.countNonZero(mask[y1:y2, x1:x2]) < min_pixels:
            continue
        boxes.append((int(x1), int(y1), int(x2), int(y2)))
    return boxes


def hand_gate(
    shape: tuple[int, ...], points: list[tuple[int, int]], radius: int = 110
) -> Mask:
    gate = np.zeros(shape, np.uint8)
    for point in points:
        cv2.circle(gate, (int(point[0]), int(point[1])), radius, 255, -1)
    return gate


def confirm_persistence(
    candidate: MatLike,
    future_frame: Image,
    future_occlusion: MatLike | None = None,
    *,
    threshold: int = 16,
    later_frame: Image | None = None,
    later_occlusion: MatLike | None = None,
) -> MatLike:
    _, future_strokes = stroke_strength(future_frame)
    future_ink = cv2.dilate(
        np.asarray(future_strokes >= threshold, dtype=np.uint8),
        CONFIRM_KERNEL,
    )
    confirmed = cv2.bitwise_and(candidate, future_ink)
    if future_occlusion is not None:
        confirmed[future_occlusion != 0] = 0
    if later_frame is not None:
        _, later_strokes = stroke_strength(later_frame)
        later_ink = cv2.dilate(
            np.asarray(later_strokes >= threshold, dtype=np.uint8),
            CONFIRM_KERNEL,
        )
        visibly_gone = later_ink == 0
        if later_occlusion is not None:
            visibly_gone &= later_occlusion == 0
        confirmed[visibly_gone] = 0
    return confirmed


class TemporalActiveInk:
    def __init__(
        self,
        board_mask: MatLike,
        *,
        lag_seconds: float = 8,
        active_seconds: float = 10,
        sample_seconds: float = 1,
    ) -> None:
        self.board_mask = board_mask
        self.lag_seconds = lag_seconds
        self.active_seconds = active_seconds
        self.sample_seconds = sample_seconds
        self.history: deque[tuple[float, Image, MatLike | None]] = deque()
        self.events: deque[tuple[float, MatLike]] = deque()
        self.last_result: ActiveInkResult | None = None

    def update(
        self,
        frame: Image,
        seconds: float,
        occlusion_mask: MatLike | None = None,
        hand_points: list[tuple[int, int]] | None = None,
        confirmation_frame: Image | None = None,
        confirmation_occlusion: MatLike | None = None,
        later_frame: Image | None = None,
        later_occlusion: MatLike | None = None,
    ) -> ActiveInkResult:
        if frame.shape[:2] != self.board_mask.shape:
            raise ValueError("frame and board mask sizes differ")
        if self.history and seconds < self.history[-1][0]:
            raise ValueError("timestamps must strictly increase")
        if self.history and seconds - self.history[-1][0] < self.sample_seconds:
            assert self.last_result is not None, (
                "a full update appends to history and sets last_result together; "
                "None means an update failed between the two and was not re-raised"
            )
            active = self.last_result.active_mask.copy()
            if occlusion_mask is not None:
                active[occlusion_mask != 0] = 0
            return ActiveInkResult(
                self.last_result.added_mask,
                self.last_result.hand_added_mask,
                active,
                region_boxes(active),
                self.last_result.raw_added_mask,
            )
        earlier: tuple[float, Image, MatLike | None] | None = None
        for sample in reversed(self.history):
            if sample[0] <= seconds - self.lag_seconds:
                earlier = sample
                break
        zero = np.zeros(self.board_mask.shape, np.uint8)
        if earlier is None:
            raw, added = zero.copy(), zero.copy()
        else:
            raw, added = comparison_masks(
                earlier[1],
                frame,
                self.board_mask,
                earlier[2],
                occlusion_mask,
            )
            n, labels, stats, _ = cv2.connectedComponentsWithStats(added)
            keep = np.zeros(n, bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 2
            added = np.asarray(keep[labels], dtype=np.uint8) * 255
        hand_added = (
            cv2.bitwise_and(added, hand_gate(added.shape, hand_points))
            if hand_points
            else zero.copy()
        )
        if confirmation_frame is not None:
            hand_added = confirm_persistence(
                hand_added,
                confirmation_frame,
                confirmation_occlusion,
                later_frame=later_frame,
                later_occlusion=later_occlusion,
            )
        if cv2.countNonZero(hand_added):
            self.events.append((seconds, hand_added))
        while self.events and self.events[0][0] < seconds - self.active_seconds:
            self.events.popleft()
        active = zero.copy()
        for _, event in self.events:
            cv2.bitwise_or(active, event, dst=active)
        if occlusion_mask is not None:
            active[occlusion_mask != 0] = 0
        self.history.append(
            (
                seconds,
                frame.copy(),
                None if occlusion_mask is None else occlusion_mask.copy(),
            )
        )
        while (
            len(self.history) > 1 and self.history[1][0] <= seconds - self.lag_seconds
        ):
            self.history.popleft()
        result = ActiveInkResult(added, hand_added, active, region_boxes(active), raw)
        self.last_result = result
        return result


class WritingActivity:
    def __init__(
        self,
        board: Mask,
        *,
        active_seconds: float = 10,
        lag_seconds: float = 8,
        sample_seconds: float = 1,
        presenter_erosion: int = 0,
    ) -> None:
        self.board = board
        self.active_seconds = active_seconds
        self.lag_seconds = lag_seconds
        self.sample_seconds = sample_seconds
        self.history: deque[tuple[float, Image, MatLike]] = deque()
        self.events: deque[tuple[float, Mask]] = deque()
        self.erosion_kernel: MatLike | None = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * presenter_erosion + 1,) * 2
            )
            if presenter_erosion
            else None
        )
        self.active_unoccluded: Mask = np.zeros_like(board)
        self.active_roi: tuple[int, int, int, int] | None = None

    def boxes_for(self, presenter: MatLike) -> list[Rect]:
        if self.active_roi is None:
            return []
        x1, y1, x2, y2 = self.active_roi
        roi = np.s_[y1:y2, x1:x2]
        visible = cv2.bitwise_and(
            self.active_unoccluded[roi],
            cv2.bitwise_not(self._occlusion(presenter[roi])),
        )
        return [
            [x1 + a, y1 + b, x1 + c, y1 + d] for a, b, c, d in region_boxes(visible)
        ]

    def update(
        self,
        frame: Image,
        seconds: float,
        presenter: MatLike,
        hands: list[tuple[int, int]],
        future: Image | None,
        future_presenter: MatLike | None,
        later: Image | None,
        later_presenter: MatLike | None,
    ) -> list[Rect]:
        if self.history and seconds - self.history[-1][0] < self.sample_seconds:
            raise ValueError("call WritingActivity only at sample times")
        earlier = next(
            (
                sample
                for sample in reversed(self.history)
                if sample[0] <= seconds - self.lag_seconds
            ),
            None,
        )
        accepted = np.zeros(self.board.shape, np.uint8)
        if earlier is not None and hands and future is not None:
            for hx, hy in hands:
                x1, x2 = max(0, hx - 130), min(self.board.shape[1], hx + 131)
                y1, y2 = max(0, hy - 130), min(self.board.shape[0], hy + 131)
                if x2 <= x1 or y2 <= y1:
                    continue
                roi = np.s_[y1:y2, x1:x2]
                _, added = comparison_masks(
                    earlier[1][roi],
                    frame[roi],
                    self.board[roi],
                    self._occlusion(earlier[2][roi]),
                    self._occlusion(presenter[roi]),
                )
                count, labels, stats, _ = cv2.connectedComponentsWithStats(added)
                keep = np.zeros(count, bool)
                keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 2
                added = np.asarray(keep[labels], dtype=np.uint8) * 255
                gate = np.zeros_like(added)
                cv2.circle(gate, (hx - x1, hy - y1), 110, 255, -1)
                candidate = cv2.bitwise_and(added, gate)
                confirmed = confirm_persistence(
                    candidate,
                    future[roi],
                    future_presenter[roi] if future_presenter is not None else None,
                    later_frame=later[roi] if later is not None else None,
                    later_occlusion=later_presenter[roi]
                    if later_presenter is not None
                    else None,
                )
                cv2.bitwise_or(accepted[roi], confirmed, dst=accepted[roi])
        if cv2.countNonZero(accepted):
            self.events.append((seconds, accepted))
        while self.events and self.events[0][0] < seconds - self.active_seconds:
            self.events.popleft()
        active = np.zeros_like(self.board)
        for _, event in self.events:
            cv2.bitwise_or(active, event, dst=active)
        self.active_unoccluded = active
        points = cv2.findNonZero(active)
        if points is None:
            self.active_roi = None
        else:
            x, y, width, height = cv2.boundingRect(points)
            self.active_roi = (
                max(0, x - 20),
                max(0, y - 12),
                min(self.board.shape[1], x + width + 20),
                min(self.board.shape[0], y + height + 12),
            )
        self.history.append((seconds, frame.copy(), presenter.copy()))
        while (
            len(self.history) > 1 and self.history[1][0] <= seconds - self.lag_seconds
        ):
            self.history.popleft()
        return self.boxes_for(presenter)

    def _occlusion(self, mask: MatLike) -> MatLike:
        if self.erosion_kernel is None:
            return mask
        return cv2.erode(mask, self.erosion_kernel)
