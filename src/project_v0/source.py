from __future__ import annotations

import io
import queue
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from types import TracebackType
from typing import IO, NamedTuple, TypedDict, TypeIs, override

import cv2
import numpy as np
from cv2.typing import MatLike

from .json_input import parse
from .records import Audio, AudioFormat, HeldFrame, Image, SourceFrame


class Source(ABC):
    fps: float
    size: tuple[int, int]
    sample_aspect_ratio: float
    audio: AudioFormat

    @abstractmethod
    def frames(self) -> Iterator[SourceFrame]:
        pass

    @abstractmethod
    def take(self, index: int) -> HeldFrame:
        pass


class StreamHeader(TypedDict, total=False):
    codec_type: str
    width: int
    height: int
    r_frame_rate: str
    sample_aspect_ratio: str
    sample_rate: str
    channels: int


class StreamHeaders(TypedDict):
    streams: list[StreamHeader]


class VideoFile(Source):
    def __init__(self, path: Path) -> None:
        self.path = path
        found = parse(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type,width,height,r_frame_rate,"
                    "sample_aspect_ratio,sample_rate,channels",
                    "-of",
                    "json",
                    str(path),
                ]
            ),
            StreamHeaders,
        )["streams"]
        video = next((s for s in found if s.get("codec_type") == "video"), None)
        if video is None or not {"width", "height", "r_frame_rate"} <= set(video):
            raise ValueError(f"No video stream in {path}")
        self.fps = float(Fraction(video["r_frame_rate"]))
        self.size = (video["width"], video["height"])
        sar = video.get("sample_aspect_ratio", "1:1")
        if sar in ("N/A", "0:1"):
            raise ValueError(
                "Source sample aspect ratio is unknown; prepare explicit "
                "canonical geometry"
            )
        self.sample_aspect_ratio = float(Fraction(sar.replace(":", "/")))
        sound = next((s for s in found if s.get("codec_type") == "audio"), None)
        self.audio = (
            AudioFormat(int(sound.get("sample_rate", "0")), sound.get("channels", 0))
            if sound is not None
            else AudioFormat(0, 0)
        )
        self.delivered = self.taken = 0
        self.trailing = cv2.VideoCapture(str(path))
        if not self.trailing.isOpened():
            raise ValueError(f"Cannot open {path}")
        self.decoders: list[subprocess.Popen[bytes]] = []
        self.sound: IO[bytes] = io.BytesIO()
        if self.audio.channels:
            decoder = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(path),
                    "-map",
                    "0:a:0",
                    "-af",
                    "aresample=async=1:first_pts=0",
                    "-f",
                    "s16le",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    str(self.audio.rate),
                    "-ac",
                    str(self.audio.channels),
                    "-",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
            )
            assert decoder.stdout is not None, "made with stdout=PIPE"
            self.decoders.append(decoder)
            self.sound = decoder.stdout

    @override
    def frames(self) -> Iterator[SourceFrame]:
        capture = cv2.VideoCapture(str(self.path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open {self.path}")
            shape = self.size[::-1]
            index = 0
            while True:
                okay, image = capture.read()
                if not okay:
                    return
                if image.shape[:2] != shape:
                    raise ValueError(f"Video changed geometry at frame {index}")
                if not is_image(image):
                    raise ValueError(f"Video frame {index} is not 8-bit BGR")
                self.delivered = index + 1
                yield SourceFrame(index, index / self.fps, image)
                index += 1
        finally:
            capture.release()

    @override
    def take(self, index: int) -> HeldFrame:
        assert index == self.taken, (
            "take() is asked once per frame, in order; frame "
            f"{index} after {self.taken} frames taken is a pipeline bug"
        )
        assert index < self.delivered, (
            f"take({index}) before frames() gave it ({self.delivered} so far) "
            "is a pipeline bug: an output waits for its frame"
        )
        okay, image = self.trailing.read()
        if not okay or not is_image(image) or image.shape[:2] != self.size[::-1]:
            raise ValueError(f"The second read of {self.path} failed at {index}")
        self.taken += 1
        return HeldFrame(image, self.samples(index))

    def samples(self, index: int) -> Audio:
        rate, channels = self.audio
        start = round(index * rate / self.fps)
        count = round((index + 1) * rate / self.fps) - start
        audio: Audio = np.zeros((count, channels), np.int16)
        data = self.sound.read(count * channels * 2)
        audio.reshape(-1)[: len(data) // 2] = np.frombuffer(
            data, np.int16, len(data) // 2
        )
        return audio

    def close(self) -> None:
        self.trailing.release()
        self.sound.close()
        for decoder in self.decoders:
            decoder.kill()
            decoder.wait()

    def __enter__(self) -> VideoFile:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()


def is_image(value: MatLike) -> TypeIs[Image]:
    return (
        isinstance(value, np.ndarray)
        and value.dtype == np.uint8
        and value.ndim == 3
        and value.shape[2] == 3
    )


type Clock = Callable[[], float]
"""Seconds on a monotonic clock."""
type Sleep = Callable[[float], None]
"""Wait this many seconds."""


class Arrival(NamedTuple):
    scheduled: float
    ready: float
    handed: float


type Decoded = tuple[SourceFrame, float] | BaseException | None
"""A decoded frame and its ready time, a decoding error, or the end."""


class Pacing:
    def __init__(
        self, fps: float, clock: Clock = time.monotonic, sleep: Sleep = time.sleep
    ) -> None:
        self.fps, self.clock, self.sleep = fps, clock, sleep
        self.start = 0.0
        self.arrivals: list[Arrival] = []
        self.stop = threading.Event()

    def now(self) -> float:
        return self.clock() - self.start


class Paced(Source):
    def __init__(self, source: Source, pacing: Pacing, ahead: int = 8) -> None:
        assert source.fps == pacing.fps, (
            "the schedule is i / fps of the source; another rate would pace "
            "it at the wrong speed"
        )
        self.source, self.pacing, self.ahead = source, pacing, ahead
        self.fps, self.size = source.fps, source.size
        self.sample_aspect_ratio = source.sample_aspect_ratio
        self.audio = source.audio

    @override
    def frames(self) -> Iterator[SourceFrame]:
        pacing = self.pacing
        decoded: queue.Queue[Decoded] = queue.Queue(self.ahead)
        done = threading.Event()

        def put(item: Decoded) -> bool:
            while not done.is_set():
                try:
                    decoded.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def decode() -> None:
            try:
                for frame in self.source.frames():
                    if not put((frame, pacing.now())):
                        return
                put(None)
            except BaseException as error:
                put(error)

        pacing.start = pacing.clock()
        thread = threading.Thread(target=decode, daemon=True)
        thread.start()
        try:
            index = 0
            while not pacing.stop.is_set():
                scheduled = index / self.fps
                while (wait := scheduled - pacing.now()) > 0:
                    pacing.sleep(wait)
                item = decoded.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise RuntimeError("Decoding the paced source failed") from item
                frame, ready = item
                pacing.arrivals.append(Arrival(scheduled, ready, pacing.now()))
                index += 1
                yield frame
        finally:
            done.set()
            thread.join()

    @override
    def take(self, index: int) -> HeldFrame:
        assert index < len(self.pacing.arrivals), (
            f"take({index}) before frames() handed it out "
            f"({len(self.pacing.arrivals)} so far) is a pipeline bug"
        )
        return self.source.take(index)
