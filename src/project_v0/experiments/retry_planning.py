from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, TypedDict

from ..evaluation_protocol import COORDINATES
from ..framing.crop_planner import PlannerInput
from ..framing.frame_composition import OUTPUT_SIZE, composition_views, layout
from ..json_input import read, read_lines
from ..perception.interpolation import (
    Presenter,
    PresenterInput,
    PresenterObservation,
    Samples,
    Span,
    box_at,
)
from ..pipeline import planner
from ..records import (
    BoardFile,
    BoardGeometry,
    BodyBox,
    ConfirmedRow,
    Decision,
    Detection,
    DetectorEvidence,
    DetectorSamples,
    PresenterRow,
    Settings,
    Trace,
    VideoInfo,
)
from ..settings import SETTINGS, planner_settings
from ..setup import EARLY_SECONDS
from ..stepping import Pairs

PLANNER = {
    "presenter_absence_seconds",
    "transition_seconds",
    "trail_seconds",
    "smoothing",
    "head_rule",
}


class StoredPose(TypedDict):
    pose: DetectorEvidence


class StoredVideo(TypedDict):
    source: VideoInfo


class StoredExecution(TypedDict):
    settings: Settings


class StoredCheckpoint(TypedDict):
    videos: list[StoredVideo]
    execution: StoredExecution


class StoredSample(NamedTuple):
    head: Detection | None


def stored_head(sample: StoredSample) -> Detection | None:
    return sample.head


class StoredRun(NamedTuple):
    work: Path
    video_info: VideoInfo
    settings: Settings
    geometry: BoardGeometry
    stride: int
    display_width: int


def stored_run(work: Path | str) -> StoredRun:
    work = Path(work)
    checkpoint = work.parent / f"{work.name.split('-', 1)[0]}.crops.json.gz"
    result = read(checkpoint, StoredCheckpoint)
    observations = read(work / "observations.json", StoredPose)
    return StoredRun(
        work=work,
        video_info=result["videos"][0]["source"],
        settings=result["execution"]["settings"],
        geometry=read(work / "board.json", BoardFile)["geometry"],
        stride=observations["pose"]["detector_stride"],
        display_width=observations["pose"]["input_size"][0],
    )


def replan(
    work: Path | str, overrides: Settings | None = None
) -> tuple[StoredRun, list[Decision]]:
    run = stored_run(work)
    if run.settings.get("pose_backend", "yolo") != "yolo":
        raise ValueError("Only YOLO runs can be re-planned")
    if set(overrides or {}) - PLANNER:
        raise ValueError(
            f"Not planner settings: {sorted(set(overrides or {}) - PLANNER)}"
        )
    settings: Settings = {**run.settings, **(overrides or {})}
    assert not set(settings) - SETTINGS, (
        "the run checked its own settings against SETTINGS and the overrides are "
        "checked against PLANNER above; a failure means the run was made by a "
        "version with other settings"
    )
    info, work, stride = run.video_info, run.work, run.stride
    fps, size = info["fps"], (info["width"], info["height"])
    heads = read(work / "yolo-heads.json", DetectorSamples)["heads"]
    bodies = iter(read_lines(work / "presenter.jsonl.gz", PresenterRow))
    rows = iter(read_lines(work / "sections.jsonl.gz", ConfirmedRow))
    samples: Samples[StoredSample] = Samples(stride)
    presenter = Presenter(fps, size, run.display_width, round(EARLY_SECONDS * fps))
    chain = planner(run.geometry, size, fps, planner_settings(settings))
    pairs: Pairs[ConfirmedRow, PresenterObservation] = Pairs()

    def observe(spans: list[Span[StoredSample]]) -> list[PresenterObservation]:
        seen: list[PresenterObservation] = []
        for span in spans:
            box = next(bodies)["body"]
            body: BodyBox | None = None if box is None else {"box": box}
            seen += presenter.tick(PresenterInput(body, box_at(span, stored_head)))
        return seen

    def plan(
        matched: list[tuple[ConfirmedRow, PresenterObservation]],
    ) -> list[Decision]:
        out: list[Decision] = []
        for row, seen in matched:
            out += chain.tick(PlannerInput(row, seen.row, seen.face))
        return out

    decisions: list[Decision] = []
    for index in range(info["frames"]):
        sample = StoredSample(heads[index // stride]) if index % stride == 0 else None
        decisions += plan(pairs.add([next(rows)], observe(samples.tick(sample))))
    last = observe(samples.finish()) + presenter.finish()
    decisions += plan(pairs.add([], last)) + chain.finish()
    assert pairs.empty() and len(decisions) == info["frames"], (
        "a finished run stores one presenter and one sections row per frame"
    )
    return run, decisions


def trace(video_info: VideoInfo, decisions: list[Decision]) -> Trace:
    return {
        "schema": "framing-trace-v1",
        "coordinates": COORDINATES,
        "system": "project_v0",
        "source": video_info,
        "output_size": OUTPUT_SIZE,
        "output_fps": video_info["fps"],
        "frames": [
            {
                "source_frame": i,
                "views": composition_views(
                    *layout(d, video_info["sample_aspect_ratio"])
                ),
            }
            for i, d in enumerate(decisions)
        ],
        "provenance": {"replanned_from": str(Path(video_info["path"]))},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="trace .json")
    parser.add_argument("--settings", type=Path, help="planner settings JSON")
    parser.add_argument("--decisions", type=Path, help="also write decisions.jsonl")
    args = parser.parse_args(argv)
    overrides: Settings = read(args.settings, Settings) if args.settings else {}
    run, decisions = replan(args.work, overrides)
    with args.output.open("x") as stream:
        json.dump(trace(run.video_info, decisions), stream)
    if args.decisions:
        with args.decisions.open("x") as stream:
            for d in decisions:
                stream.write(json.dumps(d, allow_nan=False) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
