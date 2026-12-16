from __future__ import annotations

from pathlib import Path

import cv2

from .evaluation_protocol import COORDINATES, sha256
from .framing.frame_composition import OUTPUT_SIZE
from .pipeline import run
from .records import Settings, Trace, VideoInfo
from .settings import checked, planner_settings
from .setup import EARLY_SECONDS
from .sink import Discard, WorkdirTracer
from .source import VideoFile


def trace_run(
    video: Path, video_info: VideoInfo, native: Path, settings: Settings
) -> Trace:
    backend = checked(settings).backend
    if not video_info["frame_clock"]["constant_rate"]:
        raise ValueError(
            "Runtime observation chain requires aligned constant-rate frames"
        )
    transition = planner_settings(settings).transition_seconds
    cv2.setNumThreads(2)
    with VideoFile(video) as source:
        found = (source.fps, source.size, source.sample_aspect_ratio)
        expected = (
            video_info["fps"],
            (video_info["width"], video_info["height"]),
            video_info["sample_aspect_ratio"],
        )
        if found != expected:
            raise ValueError(
                f"Video headers give rate, size and pixel aspect {found}; its "
                f"frames give {expected}"
            )
        work = WorkdirTracer(
            native,
            video_info["sha256"],
            pacing="Not paced: frames are taken as fast as they decode.",
        )
        result = run(source, Discard(work), settings=settings)
    if result.observations["frames"] != video_info["frames"]:
        raise ValueError(
            f"Decoded {result.observations['frames']} frames; the video has "
            f"{video_info['frames']}"
        )
    evidence = work.written_observations()
    package = Path(__file__).parent
    return {
        "schema": "framing-trace-v1",
        "coordinates": COORDINATES,
        "system": "project_v0",
        "source": video_info,
        "output_size": OUTPUT_SIZE,
        "output_fps": video_info["fps"],
        "frames": work.frames,
        "provenance": {
            "input_contract": "video-only-fresh-v1",
            "fresh_video_processing": True,
            "source_identity_verified": True,
            "source_identity_basis": "producer_sha256",
            "variant": "runtime_yolo_v1",
            "pose_backend": backend,
            "board_activity_inference": True,
            "fresh_pose_inference": True,
            "board_detection": result.board.receipt,
            "observations": evidence,
            "decisions_sha256": work.sha256("decisions.jsonl"),
            "runtime_code_sha256": {
                str(p.relative_to(package)): sha256(p)
                for p in sorted(package.rglob("*.py"))
            },
            "processing_internals": [
                "pipeline.run",
                "framing.crop_planner.CropPlanner",
                "framing.virtual_camera.VirtualCamera",
                "framing.frame_composition.composition_views",
            ],
            "lookahead": {
                "frames": evidence["lookahead"],
                "warm_up_frames": evidence["warm_up"],
                "pixel_activity_seconds": [4, 8],
                "persistence_seconds": [12, 16, 20, 24, 28],
                "background": f"25 samples over the first {EARLY_SECONDS:g} s",
                "head_scale": (
                    f"median so far (over the first {EARLY_SECONDS:g} s before it ends)"
                ),
                "transition_seconds": transition,
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    from .trace_job import trace_job

    return trace_job("project_v0", trace_run, argv, evaluation_required=False)
