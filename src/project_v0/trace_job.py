from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import math
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from types import CodeType
from typing import NotRequired, Protocol, TypedDict

from .evaluation_protocol import sha256, validate_trace
from .json_input import parse, read
from .records import CropResult, Provenance, Settings, Trace, TraceFrame, VideoInfo
from .video_clock import ProbeDocument, frame_clock


class Processor(Protocol):
    __code__: CodeType

    def __call__(
        self, video: Path, video_info: VideoInfo, work: Path, settings: Settings, /
    ) -> Trace: ...


class ProgressEntry(TypedDict):
    video: str
    sha256: str
    frames: int
    result: str


class Progress(TypedDict):
    state: str
    total_videos: int
    completed: list[ProgressEntry]
    current_video: NotRequired[str]


class ErrorInfo(TypedDict):
    type: str
    message: str


class CropError(TypedDict):
    schema: str
    system: str
    complete: bool
    error: ErrorInfo
    wall_seconds: float


def inspect_video(video: Path) -> VideoInfo:
    document = parse(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-threads",
                "2",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-show_frames",
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate,time_base,nb_read_frames,sample_aspect_ratio,side_data_list:frame=best_effort_timestamp",
                "-of",
                "json",
                str(video),
            ],
            stderr=subprocess.PIPE,
        ),
        ProbeDocument,
    )
    metadata = document["streams"][0]
    rate, clock = frame_clock(metadata, document["frames"])
    if any(s.get("rotation", 0) != 0 for s in metadata.get("side_data_list", [])):
        raise ValueError("Rotated sources must be prepared into canonical orientation")
    sar_value = metadata.get("sample_aspect_ratio", "1:1")
    if sar_value in ("N/A", "0:1"):
        raise ValueError(
            "Source sample aspect ratio is unknown; prepare explicit canonical geometry"
        )
    sar = float(Fraction(sar_value.replace(":", "/")))
    frames = int(metadata["nb_read_frames"])
    if frames != len(document["frames"]):
        raise ValueError("Decoded count and presentation timestamp count differ")
    if frames < 1 or not math.isfinite(sar) or sar <= 0:
        raise ValueError("Invalid decoded source geometry/frame count")
    digest = sha256(video)
    return {
        "id": video.stem + "-" + digest[:12],
        "path": str(video),
        "sha256": digest,
        "width": int(metadata["width"]),
        "height": int(metadata["height"]),
        "sample_aspect_ratio": sar,
        "fps": float(rate),
        "frames": frames,
        "frame_clock": clock,
    }


def crop_trace(
    system: str,
    video_info: VideoInfo,
    crops: Iterable[Sequence[float]],
    output_size: Sequence[int],
    *,
    canvas: Sequence[float] | None = None,
    provenance: Provenance | None = None,
) -> Trace:
    from .evaluation_protocol import COORDINATES, fit_rect

    canvas = canvas or [video_info["width"], video_info["height"]]
    rows: list[TraceFrame] = []
    for index, crop in enumerate(crops):
        box = [
            float(crop[0]) * video_info["width"] / canvas[0],
            float(crop[1]) * video_info["height"] / canvas[1],
            float(crop[2]) * video_info["width"] / canvas[0],
            float(crop[3]) * video_info["height"] / canvas[1],
        ]
        rows.append(
            {
                "source_frame": index,
                "views": [
                    {
                        "role": "material",
                        "source": box,
                        "destination": fit_rect(
                            box, [0, 0, *output_size], video_info["sample_aspect_ratio"]
                        ),
                    }
                ],
            }
        )
    return {
        "schema": "framing-trace-v1",
        "coordinates": COORDINATES,
        "system": system,
        "source": video_info,
        "output_size": list(output_size),
        "output_fps": video_info["fps"],
        "frames": rows,
        "provenance": {
            "source_identity_verified": True,
            "source_identity_basis": "producer_sha256",
            "fresh_video_processing": True,
            **(provenance or {}),
        },
    }


def code_inventory() -> dict[str, str]:
    root = Path(__file__).parent
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))}


def trace_job(
    system: str,
    processor: Processor,
    argv: Sequence[str] | None = None,
    *,
    evaluation_required: bool = True,
) -> int:
    parser = argparse.ArgumentParser(
        description="Execute fresh video processing and emit unified crop data"
    )
    parser.add_argument(
        "--evaluation", action="store_true", required=evaluation_required
    )
    parser.add_argument("--video", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settings", type=Path)
    args = parser.parse_args(argv)
    output: Path = args.output.resolve()
    started = time.monotonic()
    timestamp = datetime.now(UTC).isoformat()
    try:
        if output.exists():
            raise FileExistsError(output)
        videos: list[Path] = [v.expanduser().resolve(strict=True) for v in args.video]
        if len(set(videos)) != len(videos):
            raise ValueError("Duplicate video paths")
        settings: Settings = read(args.settings, Settings) if args.settings else {}
        work = output.with_name(output.stem + ".work")
        work.mkdir(parents=True, exist_ok=False)
        code_hashes = code_inventory()
        traces: list[Trace] = []
        progress: Progress = {
            "state": "running",
            "total_videos": len(videos),
            "completed": [],
        }
        with contextlib.redirect_stdout(sys.stderr):
            for video_index, video in enumerate(videos):
                progress["current_video"] = str(video)
                (work / "progress.json").write_text(
                    json.dumps(progress, indent=2) + "\n"
                )
                video_info = inspect_video(video)
                trace = processor(
                    video,
                    video_info,
                    work / f"{video_index:03d}-{video_info['id']}",
                    settings,
                )
                if code_inventory() != code_hashes:
                    raise ValueError("Producer Python source changed during processing")
                validate_trace(trace)
                if trace["system"] != system or trace["source"] != video_info:
                    raise ValueError("Processor changed source or system identity")
                if [f["source_frame"] for f in trace["frames"]] != list(
                    range(video_info["frames"])
                ):
                    raise ValueError(
                        "Crops do not cover every decoded source frame exactly once"
                    )
                if sha256(video) != video_info["sha256"]:
                    raise ValueError("Video changed during processing")
                trace.setdefault("provenance", {}).update(
                    {"fresh_video_processing": True}
                )
                trace["provenance"]["processor_sha256"] = sha256(
                    Path(processor.__code__.co_filename)
                )
                checkpoint = work / f"{video_index:03d}.crops.json.gz"
                checkpoint_result: CropResult = {
                    "schema": "crop-result-v1",
                    "system": system,
                    "complete": True,
                    "videos": [trace],
                    "execution": {
                        "started_at_utc": timestamp,
                        "settings": settings,
                        "processing": "fresh video processing; completed batch input",
                    },
                }
                with gzip.open(checkpoint, "wt") as stream:
                    json.dump(checkpoint_result, stream, allow_nan=False)
                progress["completed"].append(
                    {
                        "video": str(video),
                        "sha256": video_info["sha256"],
                        "frames": video_info["frames"],
                        "result": str(checkpoint),
                    }
                )
                (work / "progress.json").write_text(
                    json.dumps(progress, indent=2) + "\n"
                )
                traces.append(trace)
        result: CropResult = {
            "schema": "crop-result-v1",
            "system": system,
            "complete": True,
            "videos": traces,
            "execution": {
                "started_at_utc": timestamp,
                "wall_seconds": time.monotonic() - started,
                "settings": settings,
                "adapter_runtime_sha256": sha256(Path(__file__)),
                "producer_python_sha256": code_hashes,
                "processing": "fresh decoding and prototype processing; no saved crop replay",
            },
        }
        payload = json.dumps(result, allow_nan=False) + "\n"
        if output.suffix == ".gz":
            with gzip.open(output, "xt") as stream:
                stream.write(payload)
        else:
            with output.open("x") as stream:
                stream.write(payload)
        progress["state"] = "complete"
        (work / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
        sys.stdout.write(
            json.dumps(
                {
                    "schema": "crop-result-receipt-v1",
                    "system": system,
                    "complete": True,
                    "output": str(output),
                    "sha256": sha256(output),
                    "videos": len(traces),
                }
            )
            + "\n"
        )
        return 0
    except Exception as error:
        if "progress" in locals():
            progress["state"] = "failed"
            (work / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
        failure: CropError = {
            "schema": "crop-error-v1",
            "system": system,
            "complete": False,
            "error": {"type": type(error).__name__, "message": str(error)},
            "wall_seconds": time.monotonic() - started,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_name(output.name + ".error.json").write_text(
            json.dumps(failure, allow_nan=False) + "\n"
        )
        sys.stderr.write(json.dumps(failure, allow_nan=False) + "\n")
        return 2
