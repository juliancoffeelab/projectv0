from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterable, Iterator
from typing import override


class Stepper[In, Out](ABC):
    lookahead: int

    @abstractmethod
    def tick(self, item: In) -> list[Out]:
        pass

    @abstractmethod
    def finish(self) -> list[Out]:
        pass

    def outputs(self, items: Iterable[In]) -> Iterator[Out]:
        for item in items:
            yield from self.tick(item)
        yield from self.finish()


class Window[T]:
    def __init__(self) -> None:
        self.items: list[T] = []
        self.first = 0

    @property
    def end(self) -> int:
        return self.first + len(self.items)

    def append(self, item: T) -> None:
        self.items.append(item)

    def __getitem__(self, index: int) -> T:
        assert self.first <= index < self.end, (
            "a block reads only the frames its lookahead and its drop() keep; "
            f"frame {index} outside [{self.first}, {self.end}) means they disagree"
        )
        return self.items[index - self.first]

    def get(self, index: int) -> T | None:
        return self[index] if index < self.end else None

    def span(self, start: int, stop: int) -> list[T]:
        assert start >= self.first, (
            "a block reads only the frames its drop() keeps; an earlier start "
            "means they disagree"
        )
        return self.items[start - self.first : stop - self.first]

    def drop(self, before: int) -> None:
        cut = before - self.first
        if cut > 0:
            del self.items[:cut]
            self.first = before


class Sliding[In, Out](Stepper[In, Out]):
    def __init__(self, lookahead: int, behind: int) -> None:
        self.lookahead, self.behind = lookahead, behind
        self.inputs: Window[In] = Window()
        self.next = 0

    @override
    def tick(self, item: In) -> list[Out]:
        self.inputs.append(item)
        return self.advance(self.inputs.end - self.lookahead - 1)

    @override
    def finish(self) -> list[Out]:
        return self.advance(self.inputs.end - 1)

    def advance(self, last: int) -> list[Out]:
        out: list[Out] = []
        while self.next <= last:
            out.append(self.step(self.next))
            self.next += 1
            self.inputs.drop(self.next - self.behind)
        return out

    @abstractmethod
    def step(self, index: int) -> Out: ...


class Chain[A, B, C](Stepper[A, C]):
    def __init__(self, first: Stepper[A, B], second: Stepper[B, C]) -> None:
        self.first, self.second = first, second
        self.lookahead = first.lookahead + second.lookahead

    @override
    def tick(self, item: A) -> list[C]:
        return self.feed(self.first.tick(item))

    @override
    def finish(self) -> list[C]:
        return self.feed(self.first.finish()) + self.second.finish()

    def feed(self, items: list[B]) -> list[C]:
        out: list[C] = []
        for item in items:
            out += self.second.tick(item)
        return out


class Pairs[A, B]:
    def __init__(self) -> None:
        self.left: deque[A] = deque()
        self.right: deque[B] = deque()

    def add(self, left: Iterable[A], right: Iterable[B]) -> list[tuple[A, B]]:
        self.left.extend(left)
        self.right.extend(right)
        out: list[tuple[A, B]] = []
        while self.left and self.right:
            out.append((self.left.popleft(), self.right.popleft()))
        return out

    def empty(self) -> bool:
        return not self.left and not self.right
