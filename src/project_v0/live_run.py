from __future__ import annotations

import argparse
import contextlib
import json
import resource
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .evaluation_protocol import sha256
from .pipeline import run
from .records import (
    Bucket,
    MeasurementsFile,
    Series,
    Settings,
    StageSeconds,
    Statistics,
)
from .sink import NullTracer, Player, SinkTracer, WorkdirTracer
from .source import Paced, Pacing, VideoFile

BUCKET_SECONDS = 10.0


def statistics(values: Sequence[float]) -> Statistics:
    if not values:
        return {"median": 0.0, "p95": 0.0, "max": 0.0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def series(values: Sequence[float], fps: float) -> Series:
    groups: dict[int, list[float]] = {}
    for index, value in enumerate(values):
        groups.setdefault(int(index / fps // BUCKET_SECONDS), []).append(value)
    buckets: list[Bucket] = [
        {"start": key * BUCKET_SECONDS, "frames": len(group), **statistics(group)}
        for key, group in sorted(groups.items())
    ]
    return {"whole": statistics(values), "buckets": buckets}


def peak_memory() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class Measurements:
    def __init__(self, pacing: Pacing) -> None:
        self.pacing = pacing
        self.outputs: list[float] = []

    def delivered(self, index: int) -> None:
        assert index == len(self.outputs), "run delivers every frame once, in order"
        self.outputs.append(self.pacing.now())

    def result(self, stage_seconds: StageSeconds) -> MeasurementsFile:
        pacing, fps = self.pacing, self.pacing.fps
        arrivals = pacing.arrivals
        delays = [t - i / fps for i, t in enumerate(self.outputs)]
        lags = [a.handed - a.scheduled for a in arrivals]
        return {
            "frames": len(arrivals),
            "outputs": len(self.outputs),
            "stopped": pacing.stop.is_set(),
            "first_output": self.outputs[0] if self.outputs else None,
            "delay": series(delays, fps),
            "source_lag": series(lags, fps),
            "decoder_late": sum(a.ready > a.scheduled for a in arrivals),
            "stage_seconds": stage_seconds,
            "peak_memory_bytes": peak_memory(),
        }


def table(measured: MeasurementsFile) -> str:
    lines = [f"{'seconds':<16}{'median':>9}{'p95':>9}{'max':>9}"]
    for name, values in (
        ("delay", measured["delay"]),
        ("source lag", measured["source_lag"]),
    ):
        whole = values["whole"]
        lines.append(
            f"{name:<16}{whole['median']:9.2f}{whole['p95']:9.2f}{whole['max']:9.2f}"
        )
    for name, values in (
        ("delay", measured["delay"]),
        ("source lag", measured["source_lag"]),
    ):
        lines.append(
            f"{name} per 10 s (median/max): "
            + " ".join(f"{b['median']:.1f}/{b['max']:.1f}" for b in values["buckets"])
        )
    first = measured["first_output"]
    lines += [
        f"first output    {'-' if first is None else f'{first:.1f} s'}",
        f"frames          {measured['frames']} in, {measured['outputs']} out"
        + (", stopped" if measured["stopped"] else "")
        + f"; decoder late on {measured['decoder_late']}",
        f"peak memory     {measured['peak_memory_bytes'] / 2**30:.2f} GiB",
        "stage seconds   "
        + ", ".join(f"{k} {v:.1f}" for k, v in measured["stage_seconds"].items()),
    ]
    return "\n".join(lines)


def live_run(
    video: Path, *, trace: Path | None, board_json: Path | None
) -> MeasurementsFile:
    video = video.expanduser().resolve(strict=True)
    settings: Settings = (
        {"board_json": str(board_json.expanduser().resolve(strict=True))}
        if board_json is not None
        else {}
    )
    cv2.setNumThreads(2)
    with VideoFile(video) as file:
        tracer: SinkTracer = (
            WorkdirTracer(
                trace.expanduser().resolve(),
                sha256(video),
                pacing=(
                    "Paced: frame i is handed out no earlier than i / fps s after "
                    "the start, never early, never dropped (live-run)."
                ),
            )
            if trace is not None
            else NullTracer()
        )
        pacing = Pacing(file.fps)
        measurements = Measurements(pacing)
        player = Player(file.fps, file.audio, tracer, pacing.stop)
        try:
            result = run(
                Paced(file, pacing),
                player,
                settings=settings,
                delivered=measurements.delivered,
            )
        except BaseException:
            player.abort()
            raise
    measured = measurements.result(result.observations["stage_seconds"])
    if isinstance(tracer, WorkdirTracer):
        (tracer.path / "measurements.json").write_text(
            json.dumps(measured, indent=2) + "\n"
        )
    return measured


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Play a video file like a camera through project_v0"
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--trace", type=Path, help="write the findings here")
    parser.add_argument("--board-json", type=Path)
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(sys.stderr):
        measured = live_run(args.video, trace=args.trace, board_json=args.board_json)
    print(table(measured))
    return 0
