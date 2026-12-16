from __future__ import annotations

from bisect import insort
from typing import override

from .records import Detection
from .stepping import Stepper


def head_side(head: Detection) -> float:
    x1, y1, x2, y2 = head["box"]
    return max(x2 - x1, y2 - y1)


class HeadSizes(Stepper[Detection | None, float | None]):
    lookahead = 0

    def __init__(self, early: int) -> None:
        self.early = early
        self.seen: list[float] = []
        self.count = 0

    @override
    def tick(self, item: Detection | None) -> list[float | None]:
        if item is not None:
            insort(self.seen, head_side(item))
        self.count += 1
        if self.count < self.early:
            return []
        size = median(self.seen)
        return [size] * self.early if self.count == self.early else [size]

    @override
    def finish(self) -> list[float | None]:
        if 0 < self.count < self.early:
            return [median(self.seen)] * self.count
        return []


def median(ordered: list[float]) -> float | None:
    count = len(ordered)
    if not count:
        return None
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return float((ordered[middle - 1] + ordered[middle]) / 2)
