from __future__ import annotations

import gzip
import json
import os
import queue
import subprocess
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import IO, TextIO, override

import cv2
import numpy as np
from numpy.typing import NDArray

from .evaluation_protocol import sha256
from .framing.frame_composition import OUTPUT_SIZE
from .json_input import read
from .records import (
    AudioFormat,
    BoardFile,
    BoardReply,
    BoardRequest,
    ConfirmedRow,
    Decision,
    Detection,
    DetectorSample,
    DetectorSamples,
    FoundBoard,
    HandPoint,
    Image,
    InkRow,
    Observations,
    ObservationsFile,
    OutputFrame,
    PresenterRow,
    SectionsRow,
    TraceFrame,
    View,
)


class SinkTracer(ABC):
    @abstractmethod
    def ink_row(self, row: InkRow) -> None:
        pass

    @abstractmethod
    def section_row(self, row: SectionsRow) -> None:
        pass

    @abstractmethod
    def confirmed_row(self, row: ConfirmedRow) -> None:
        pass

    @abstractmethod
    def presenter_row(self, row: PresenterRow) -> None:
        pass

    @abstractmethod
    def detector_sample(self, sample: DetectorSample) -> None:
        pass

    @abstractmethod
    def board_request(self, request: BoardRequest) -> None:
        pass

    @abstractmethod
    def board_event(self, line: str) -> None:
        pass

    @abstractmethod
    def board_reply(self, reply: BoardReply) -> None:
        pass

    @abstractmethod
    def board(self, found: FoundBoard) -> None:
        pass

    @abstractmethod
    def decision(self, decision: Decision, views: list[View]) -> None:
        pass

    @abstractmethod
    def first_frame(self, image: Image) -> None:
        pass

    @abstractmethod
    def observations(self, observations: Observations) -> None:
        pass

    @abstractmethod
    def end(self) -> None:
        pass


class Sink(ABC):
    @abstractmethod
    def frame(self, frame: OutputFrame) -> None:
        pass

    @abstractmethod
    def end(self) -> None:
        pass

    @abstractmethod
    def get_tracer(self) -> SinkTracer:
        pass


class NullTracer(SinkTracer):
    @override
    def ink_row(self, row: InkRow) -> None:
        pass

    @override
    def section_row(self, row: SectionsRow) -> None:
        pass

    @override
    def confirmed_row(self, row: ConfirmedRow) -> None:
        pass

    @override
    def presenter_row(self, row: PresenterRow) -> None:
        pass

    @override
    def detector_sample(self, sample: DetectorSample) -> None:
        pass

    @override
    def board_request(self, request: BoardRequest) -> None:
        pass

    @override
    def board_event(self, line: str) -> None:
        pass

    @override
    def board_reply(self, reply: BoardReply) -> None:
        pass

    @override
    def board(self, found: FoundBoard) -> None:
        pass

    @override
    def decision(self, decision: Decision, views: list[View]) -> None:
        pass

    @override
    def first_frame(self, image: Image) -> None:
        pass

    @override
    def observations(self, observations: Observations) -> None:
        pass

    @override
    def end(self) -> None:
        pass


class Discard(Sink):
    def __init__(self, tracer: SinkTracer) -> None:
        self.tracer = tracer

    @override
    def frame(self, frame: OutputFrame) -> None:
        pass

    @override
    def end(self) -> None:
        pass

    @override
    def get_tracer(self) -> SinkTracer:
        return self.tracer


MPV = (
    "mpv",
    "--title=live-run",
    "--force-window=immediate",
    "--cache=yes",
    "--cache-secs=3600",
    "--demuxer-max-bytes=1GiB",
    "--cache-pause-initial=yes",
    "--cache-pause-wait=1",
    "--quiet",
    "--no-input-terminal",
    "-",
)
"""`Player`'s default `play`: mpv reading the stream on its stdin into its
cache, starting once 1 s is buffered, at normal speed."""


PICTURES_AHEAD = 8
"""Pictures `Encoder` queues for ffmpeg. ffmpeg opens its sound input by
reading one whole packet, about 100 ms (16384 bytes at 48 kHz stereo), after
one picture; the queue lets the sound of the next frames arrive meanwhile
(the pipe holds less than one picture)."""


class Feed:
    def __init__(self, pipe: IO[bytes], limit: int, broken: threading.Event) -> None:
        self.pipe, self.broken = pipe, broken
        self.chunks: queue.Queue[bytes | None] = queue.Queue(limit)
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()

    def write(self) -> None:
        while (chunk := self.chunks.get()) is not None:
            if self.broken.is_set():
                continue
            try:
                self.pipe.write(chunk)
                self.pipe.flush()
            except BrokenPipeError:
                self.broken.set()

    def put(self, chunk: bytes) -> None:
        self.chunks.put(chunk)

    def finish(self) -> None:
        self.chunks.put(None)
        self.thread.join()
        try:
            self.pipe.close()
        except BrokenPipeError:
            pass


class Encoder:
    def __init__(
        self,
        fps: float,
        audio: AudioFormat,
        broken: threading.Event,
        *,
        sound: Sequence[str],
        output: Sequence[str],
        stdout: int | None = None,
    ) -> None:
        self.audio = audio
        width, height = OUTPUT_SIZE
        rate = Fraction(fps).limit_denominator(100_000)
        probe = [
            "-probesize",
            "32",
            "-analyzeduration",
            "1",
            "-thread_queue_size",
            "64",
        ]
        command = [
            "ffmpeg",
            "-v",
            "error",
            *probe,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-framerate",
            f"{rate.numerator}/{rate.denominator}",
            "-i",
            "pipe:0",
        ]
        sound_in, sound_end = os.pipe()
        if audio.channels:
            command += [
                *probe,
                "-f",
                "s16le",
                "-ar",
                str(audio.rate),
                "-ac",
                str(audio.channels),
                "-i",
                f"pipe:{sound_in}",
                "-map",
                "0:v",
                "-map",
                "1:a",
                *sound,
            ]
        command += output
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=stdout, pass_fds=(sound_in,)
        )
        os.close(sound_in)
        assert self.process.stdin is not None, "made with PIPE"
        self.pictures = Feed(self.process.stdin, PICTURES_AHEAD, broken)
        self.sound = Feed(os.fdopen(sound_end, "wb"), 0, broken)

    def put(self, frame: OutputFrame) -> None:
        assert frame.audio.shape[1] == self.audio.channels, (
            "a frame's sound has its source's channels; the sink was made with "
            "another source's format"
        )
        if self.audio.channels:
            self.sound.put(np.ascontiguousarray(frame.audio).tobytes())
        self.pictures.put(np.ascontiguousarray(frame.image).tobytes())

    def finish(self) -> int:
        self.pictures.finish()
        self.sound.finish()
        return self.process.wait()

    def kill(self) -> None:
        self.process.kill()
        self.process.wait()
        self.pictures.finish()
        self.sound.finish()


class Player(Sink):
    def __init__(
        self,
        fps: float,
        audio: AudioFormat,
        tracer: SinkTracer,
        closed: threading.Event,
        play: Sequence[str] = MPV,
    ) -> None:
        self.tracer, self.closed = tracer, closed
        self.ending = threading.Event()
        self.encoder = Encoder(
            fps,
            audio,
            closed,
            sound=["-c:a", "pcm_s16le"],
            output=[
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-tune",
                "zerolatency",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "matroska",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
        )
        stream = self.encoder.process.stdout
        assert stream is not None, "made with PIPE"
        self.player = subprocess.Popen(list(play), stdin=stream)
        stream.close()
        self.watch = threading.Thread(target=self.wait, daemon=True)
        self.watch.start()

    def wait(self) -> None:
        self.player.wait()
        if not self.ending.is_set():
            self.closed.set()

    @override
    def frame(self, frame: OutputFrame) -> None:
        if self.closed.is_set():
            return
        self.encoder.put(frame)

    @override
    def end(self) -> None:
        self.ending.set()
        encoded = self.encoder.finish()
        played = self.player.wait()
        self.watch.join()
        if not self.closed.is_set() and (encoded or played):
            raise RuntimeError(
                f"Playing failed: ffmpeg exited with {encoded}, the player with {played}"
            )

    def abort(self) -> None:
        self.ending.set()
        self.player.kill()
        self.player.wait()
        self.encoder.kill()

    @override
    def get_tracer(self) -> SinkTracer:
        return self.tracer


VIDEO_FILE_OPTIONS = (
    "-c:v",
    "h264_videotoolbox",
    "-profile:v",
    "high",
    "-b:v",
    "4M",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    "-f",
    "mp4",
)
"""`Recorder`'s picture and file options: the Mac hardware H.264 encoder
at 4 Mb/s (plenty for 1280x720 lecture material), yuv420p and the index at
the start, for QuickTime."""


class Recorder(Sink):
    def __init__(
        self, path: Path, fps: float, audio: AudioFormat, tracer: SinkTracer
    ) -> None:
        self.path, self.tracer = path, tracer
        self.partial = path.with_name(f".{path.name}.partial")
        self.partial.unlink(missing_ok=True)
        self.broken = threading.Event()
        self.encoder = Encoder(
            fps,
            audio,
            self.broken,
            sound=["-c:a", "aac", "-b:a", "192k"],
            output=[*VIDEO_FILE_OPTIONS, str(self.partial)],
        )

    @override
    def frame(self, frame: OutputFrame) -> None:
        if self.broken.is_set():
            self.end()
        self.encoder.put(frame)

    @override
    def end(self) -> None:
        encoded = self.encoder.finish()
        if encoded or self.broken.is_set():
            self.partial.unlink(missing_ok=True)
            raise RuntimeError(
                f"Writing {self.path} failed: ffmpeg exited with {encoded}"
            )
        self.partial.replace(self.path)

    def abort(self) -> None:
        self.encoder.kill()
        self.partial.unlink(missing_ok=True)

    @override
    def get_tracer(self) -> SinkTracer:
        return self.tracer


EVENTS = "board-detection/events.jsonl"
"""`WorkdirTracer`'s codex event log, written line by line during the call."""


class WorkdirTracer(SinkTracer):
    NATIVE = (
        "ink-active.jsonl.gz",
        "presenter.jsonl.gz",
        "sections-unfiltered.jsonl.gz",
        "sections.jsonl.gz",
    )

    def __init__(self, path: Path, source_sha256: str, *, pacing: str) -> None:
        path.mkdir(parents=True, exist_ok=False)
        self.path, self.source_sha256, self.pacing = path, source_sha256, pacing
        self.streams: dict[str, TextIO] = {}
        self.frames: list[TraceFrame] = []
        self.masks: list[NDArray[np.uint8]] = []
        self.mask_shape: tuple[int, int] = (0, 0)
        self.heads: list[Detection | None] = []
        self.hands: list[list[HandPoint]] = []

    @override
    def decision(self, decision: Decision, views: list[View]) -> None:
        if "decisions.jsonl" not in self.streams:
            self.streams["decisions.jsonl"] = (self.path / "decisions.jsonl").open("x")
        self.streams["decisions.jsonl"].write(
            json.dumps(decision, allow_nan=False) + "\n"
        )
        self.frames.append({"source_frame": len(self.frames), "views": views})

    def row(self, name: str, record: InkRow | SectionsRow | PresenterRow) -> None:
        if name not in self.streams:
            self.streams[name] = gzip.open(self.path / name, "xt", compresslevel=1)
        self.streams[name].write(json.dumps(record, separators=(",", ":")) + "\n")

    @override
    def ink_row(self, row: InkRow) -> None:
        self.row("ink-active.jsonl.gz", row)

    @override
    def section_row(self, row: SectionsRow) -> None:
        self.row("sections-unfiltered.jsonl.gz", row)

    @override
    def confirmed_row(self, row: ConfirmedRow) -> None:
        self.row("sections.jsonl.gz", row)

    @override
    def presenter_row(self, row: PresenterRow) -> None:
        self.row("presenter.jsonl.gz", row)

    @override
    def detector_sample(self, sample: DetectorSample) -> None:
        self.masks.append(sample.mask)
        self.mask_shape = sample.shape
        self.heads.append(sample.head)
        self.hands.append(sample.hands)

    @override
    def end(self) -> None:
        np.savez_compressed(
            self.path / "yolo-masks.npz",
            masks=np.array(self.masks),
            shape=self.mask_shape,
        )
        samples: DetectorSamples = {"heads": self.heads, "hands": self.hands}
        (self.path / "yolo-heads.json").write_text(json.dumps(samples))

    @override
    def first_frame(self, image: Image) -> None:
        if not cv2.imwrite(str(self.path / "first-frame.jpg"), image):
            raise ValueError("Could not save first-frame.jpg")

    @override
    def board(self, found: FoundBoard) -> None:
        record: BoardFile = {
            "source_sha256": self.source_sha256,
            "geometry": found.geometry,
            "receipt": found.receipt,
        }
        (self.path / "board.json").write_text(json.dumps(record, indent=2) + "\n")

    @override
    def board_request(self, request: BoardRequest) -> None:
        directory = self.path / "board-detection"
        directory.mkdir()
        for image in request.images:
            (directory / image.name).write_bytes(image.png)
        (directory / "prompt.txt").write_bytes(request.prompt.encode())
        self.streams[EVENTS] = (self.path / EVENTS).open(
            "x", encoding="utf-8", newline=""
        )

    @override
    def board_event(self, line: str) -> None:
        assert EVENTS in self.streams, "board_request opens the log before any event"
        events = self.streams[EVENTS]
        events.write(line)
        events.flush()

    @override
    def board_reply(self, reply: BoardReply) -> None:
        directory = self.path / "board-detection"
        (directory / "response.json").write_bytes(reply.response.encode())
        (directory / "stderr.log").write_bytes(reply.errors.encode())
        self.close(EVENTS)

    @override
    def observations(self, observations: Observations) -> None:
        package = Path(__file__).parent
        record: ObservationsFile = {
            **observations,
            "native_sha256": {name: self.sha256(name) for name in self.NATIVE},
            "algorithm_sha256": {
                str(p.relative_to(package)): sha256(p)
                for folder in ("perception", "board_understanding")
                for p in sorted((package / folder).glob("*.py"))
            },
            "boundary": (
                "One pass over the frames from recording frame zero, without "
                "seeking; the output of frame i waits for frame "
                f"max(i, {observations['warm_up']}) + {observations['lookahead']}; "
                f"at the end of the stream the rest is flushed. {self.pacing}"
            ),
        }
        (self.path / "observations.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )

    def written_observations(self) -> ObservationsFile:
        return read(self.path / "observations.json", ObservationsFile)

    def close(self, name: str) -> None:
        if name in self.streams:
            self.streams.pop(name).close()

    def sha256(self, name: str) -> str:
        self.close(name)
        return sha256(self.path / name)
