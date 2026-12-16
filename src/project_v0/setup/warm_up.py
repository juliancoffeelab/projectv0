from __future__ import annotations

from collections import Counter
from typing import NamedTuple, override

from cv2.typing import MatLike

from ..records import BoardFrame, FoundBoard, Image
from ..stepping import Stepper
from . import empty_scene as scene
from .board_detection import BoardFinder, frame_positions


class SetupInput[T](NamedTuple):
    image: Image
    item: T


class Prepared(NamedTuple):
    board: FoundBoard
    empty: Image


class Setup[T](Stepper[SetupInput[T], T]):
    lookahead = 0

    def __init__(self, frames: int, fps: float, find_board: BoardFinder) -> None:
        self.frames, self.find_board = frames, find_board
        self.board_at = set(frame_positions(frames))
        self.empty_at = Counter(scene.empty_positions(frames, fps))
        self.board_frames: list[BoardFrame] = []
        self.halves: list[MatLike] = []
        self.last: BoardFrame
        self.held: list[T] = []
        self.seen = 0
        self.prepared: Prepared | None = None

    @property
    def board(self) -> FoundBoard:
        assert self.prepared is not None, (
            "the board is found when the warm-up ends; asked earlier, the "
            "caller does not wait for Setup's first output"
        )
        return self.prepared.board

    @property
    def empty(self) -> Image:
        assert self.prepared is not None, (
            "the empty scene is built when the warm-up ends; asked earlier, the "
            "caller does not wait for Setup's first output"
        )
        return self.prepared.empty

    @override
    def tick(self, item: SetupInput[T]) -> list[T]:
        if self.prepared is not None:
            return [item.item]
        index = self.seen
        self.seen += 1
        if index in self.board_at:
            self.board_frames.append(BoardFrame(index, item.image))
        self.halves += [scene.half(item.image)] * self.empty_at[index]
        self.last = BoardFrame(index, item.image)
        self.held.append(item.item)
        if self.seen == self.frames:
            return self.prepare()
        return []

    @override
    def finish(self) -> list[T]:
        return [] if self.prepared is not None else self.prepare()

    def chosen_board_frames(self) -> list[BoardFrame]:
        frames = list(self.board_frames)
        if any(i > self.last.number for i in self.board_at) and (
            not frames or frames[-1].number != self.last.number
        ):
            frames.append(self.last)
        return frames

    def prepare(self) -> list[T]:
        assert self.seen > 0, (
            "the warm-up ends on a frame or at the end of a stream that had "
            "one; Director refuses a stream without frames"
        )
        found = self.find_board(self.chosen_board_frames())
        self.prepared = Prepared(found, scene.empty_scene(self.halves))
        self.board_frames, self.halves = [], []
        held, self.held = self.held, []
        return held
