from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..records import Mask
from .pose_mask import PoseRow, presenter_mask

if TYPE_CHECKING:
    from cv2.typing import MatLike

TAKES = "frame (shrunk), guide mask and the empty-scene image"
PRODUCES = "the presenter mask at full size"
LOOKAHEAD_SECONDS = 0.0

FIELDS = ["Frame"] + [
    f"{prefix}_{axis}{i}"
    for prefix, count in (("body", 25), ("lh", 21), ("rh", 21))
    for i in range(count)
    for axis in ("x", "y", "c")
]


def small_size(size: tuple[int, int], scale: float) -> tuple[int, int]:
    width, height = size
    return round(width * scale), round(height * scale)


def shrink(frame: MatLike, size: tuple[int, int]) -> MatLike:
    return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)


class PresenterMask:
    board: MatLike
    background: MatLike
    open_kernel: MatLike
    close_kernel: MatLike
    search_kernel: MatLike
    fill_kernel: MatLike
    near_kernel: MatLike
    core_kernel: MatLike

    def __init__(
        self, board: Mask, background: MatLike, *, scale: float = 1 / 3
    ) -> None:
        self.height, self.width = board.shape
        self.size = small_size((self.width, self.height), scale)
        self.board = cv2.resize(board, self.size, interpolation=cv2.INTER_NEAREST)
        self.background = cv2.cvtColor(
            cv2.resize(background, self.size, interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2LAB,
        )
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        search_radius = max(2, round(15 * scale))
        self.search_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * search_radius + 1,) * 2
        )
        self.fill_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.near_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self.core_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def __call__(self, frame: MatLike, pose_row: PoseRow) -> MatLike:
        guide = presenter_mask(pose_row, (self.height, self.width, 3))
        return self.segment(self.shrink(frame), guide)

    def shrink(self, frame: MatLike) -> MatLike:
        return shrink(frame, self.size)

    def segment(self, image: MatLike, guide: MatLike) -> MatLike:
        return self.expand(self.segment_small(image, guide))

    def expand(self, small: MatLike) -> MatLike:
        return cv2.resize(
            small, (self.width, self.height), interpolation=cv2.INTER_NEAREST
        )

    def segment_small(self, image: MatLike, guide: MatLike) -> MatLike:
        pose = (
            guide
            if guide.shape[:2] == (self.size[1], self.size[0])
            else cv2.resize(guide, self.size, interpolation=cv2.INTER_NEAREST)
        )
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        search = cv2.dilate(pose, self.search_kernel)
        safe = (self.board != 0) & (search == 0)
        delta_l = lab[:, :, 0].astype(np.int16) - self.background[:, :, 0].astype(
            np.int16
        )
        sample = delta_l[::8, ::8][safe[::8, ::8]]
        shift = int(np.median(sample)) if sample.size >= 50 else 0
        l_change = cv2.absdiff(
            np.clip(lab[:, :, 0].astype(np.int16) - shift, 0, 255).astype(np.uint8),
            self.background[:, :, 0],
        )
        a_change = cv2.absdiff(lab[:, :, 1], self.background[:, :, 1])
        b_change = cv2.absdiff(lab[:, :, 2], self.background[:, :, 2])
        strength = cv2.max(l_change, cv2.max(a_change, b_change))
        changed = cv2.threshold(strength, 17, 255, cv2.THRESH_BINARY)[1]
        changed = cv2.bitwise_and(changed, self.board)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, self.open_kernel)
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, self.close_kernel)

        if cv2.countNonZero(pose) < 40:
            dark = cv2.threshold(
                lab[:, :, 0],
                max(0, int(np.median(lab[:, :, 0][self.board != 0])) - 28),
                255,
                cv2.THRESH_BINARY_INV,
            )[1]
            changed = cv2.bitwise_and(changed, dark)
            selected = self._select_without_pose(changed)
        else:
            changed = cv2.bitwise_and(changed, search)
            if sample.size >= 50:
                board_colour = np.median(lab[::8, ::8][safe[::8, ::8]], axis=0)
                coloured = np.abs(lab[:, :, 1].astype(np.int16) - board_colour[1]) >= 8
                coloured |= np.abs(lab[:, :, 2].astype(np.int16) - board_colour[2]) >= 8
                dark = lab[:, :, 0] < board_colour[0] - 18
                near_pose = cv2.dilate(pose, self.near_kernel) != 0
                changed[~(coloured | dark | near_pose)] = 0
            selected = self._select_with_pose(changed, pose)
            core = cv2.erode(pose, self.core_kernel)
            selected = cv2.bitwise_or(selected, core)

        if not cv2.countNonZero(selected):
            return np.zeros((self.size[1], self.size[0]), np.uint8)
        selected = cv2.morphologyEx(selected, cv2.MORPH_CLOSE, self.close_kernel)
        return cv2.dilate(selected, self.fill_kernel)

    def _select_with_pose(self, changed: MatLike, pose: MatLike) -> MatLike:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(changed)
        if count <= 1:
            return np.zeros_like(changed)
        overlaps = np.bincount(labels[pose != 0], minlength=count)
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = np.zeros(count, dtype=bool)
        keep[1:] = (areas[1:] >= 25) & (overlaps[1:] >= np.maximum(8, 0.03 * areas[1:]))
        selected = np.where(keep[labels], np.uint8(255), np.uint8(0))
        return cv2.morphologyEx(selected, cv2.MORPH_CLOSE, self.close_kernel)

    def _select_without_pose(self, changed: MatLike) -> MatLike:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(changed)
        ys, xs = np.nonzero(self.board)
        if not len(xs):
            return np.zeros_like(changed)
        top, bottom, left, right = ys.min(), ys.max(), xs.min(), xs.max()
        candidates = []
        for index in range(1, count):
            x, y, width, height, area = map(int, stats[index])
            if area < 140 or height < 20:
                continue
            lower = y + height >= bottom - 35
            side = x <= left + 8 or x + width >= right - 8
            deep = y + height >= top + 0.25 * (bottom - top)
            if lower or (side and deep and width < 0.35 * (right - left)):
                candidates.append(index)
        if not candidates:
            return np.zeros_like(changed)
        winner = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        return np.asarray(labels == winner, dtype=np.uint8) * 255
