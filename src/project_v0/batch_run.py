from __future__ import annotations

import argparse
import contextlib
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import cv2

from .live_run import peak_memory
from .pipeline import run
from .records import Settings, StageSeconds
from .sink import NullTracer, Recorder
from .source import VideoFile


class Summary(NamedTuple):
    frames: int
    seconds: float
    source_fps: float
    peak_memory: int
    stage_seconds: StageSeconds

    def text(self) -> str:
        fps = self.frames / self.seconds if self.seconds else 0.0
        return "\n".join(
            [
                f"frames          {self.frames}",
                f"seconds         {self.seconds:.1f}",
                f"frames/second   {fps:.1f} = "
                f"{fps / self.source_fps:.2f}x the source rate",
                f"peak memory     {self.peak_memory / 2**30:.2f} GiB",
                "stage seconds   "
                + ", ".join(f"{k} {v:.1f}" for k, v in self.stage_seconds.items()),
            ]
        )


def batch_run(video: Path, output: Path, *, board_json: Path | None) -> Summary:
    video = video.expanduser().resolve(strict=True)
    output = output.expanduser().resolve()
    settings: Settings = (
        {"board_json": str(board_json.expanduser().resolve(strict=True))}
        if board_json is not None
        else {}
    )
    cv2.setNumThreads(2)
    with VideoFile(video) as file:
        sink = Recorder(output, file.fps, file.audio, NullTracer())
        started = time.monotonic()
        try:
            result = run(file, sink, settings=settings)
        except BaseException:
            sink.abort()
            raise
        seconds = time.monotonic() - started
    observations = result.observations
    return Summary(
        observations["frames"],
        seconds,
        file.fps,
        peak_memory(),
        observations["stage_seconds"],
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a video file through project_v0 into an .mp4"
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="the .mp4 to write")
    parser.add_argument("--board-json", type=Path)
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(sys.stderr):
        summary = batch_run(args.video, args.output, board_json=args.board_json)
    print(summary.text())
    return 0
