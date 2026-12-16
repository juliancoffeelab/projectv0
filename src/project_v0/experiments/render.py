from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
from cv2.typing import MatLike

from ..evaluation_protocol import sha256, validate_trace
from ..json_input import read
from ..records import CropResult, Image


class RenderReceipt(TypedDict):
    video: str
    sha256: str
    frames: int
    crop_result_sha256: str


def encode(
    frames: Iterable[MatLike],
    size: tuple[int, int],
    fps: float,
    audio: Path,
    output: Path,
) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + ".partial.mp4")
    width, height = size
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None, (
            "Popen opens stdin when given stdin=PIPE; None means it did not"
        )
        try:
            for frame in frames:
                encoder.stdin.write(frame.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg rendering failed")
    partial.rename(output)


def render_result(result_path: Path, output: Path) -> RenderReceipt:
    result = read(result_path, CropResult)
    if result.get("schema") != "crop-result-v1" or not result.get("complete"):
        raise ValueError("Rendering requires a complete crop-result-v1")
    if len(result["videos"]) != 1:
        raise ValueError("Render one source at a time")
    trace = result["videos"][0]
    validate_trace(trace)
    source = trace["source"]
    video = Path(source["path"])
    if sha256(video) != source["sha256"]:
        raise ValueError("Source video differs from crop result")
    if [row["source_frame"] for row in trace["frames"]] != list(
        range(source["frames"])
    ):
        raise ValueError("Trace must cover every source frame")
    width, height = trace["output_size"]

    def frames() -> Iterator[Image]:
        for row in trace["frames"]:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Source ended before crop trace")
            canvas = np.full((height, width, 3), 24, np.uint8)
            for view in row["views"]:
                x1, y1, x2, y2 = map(int, view["source"])
                a, b, c, d = map(int, view["destination"])
                image = frame[y1:y2, x1:x2]
                corrected_width = max(
                    1, round(image.shape[1] * source["sample_aspect_ratio"])
                )
                image = cv2.resize(image, (corrected_width, image.shape[0]))
                scale = min((c - a) / image.shape[1], (d - b) / image.shape[0])
                canvas[b:d, a:c] = cv2.resize(
                    image,
                    (c - a, d - b),
                    interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                )
            yield canvas
        if cap.read()[0]:
            raise ValueError("Source has extra frames")

    cap = cv2.VideoCapture(str(video))
    try:
        encode(frames(), (width, height), trace["output_fps"], video, output)
    finally:
        cap.release()
    if sha256(video) != source["sha256"]:
        output.unlink()
        raise ValueError("Source changed during rendering")
    return {
        "video": str(output),
        "sha256": sha256(output),
        "frames": source["frames"],
        "crop_result_sha256": sha256(result_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = render_result(args.result.resolve(), args.output.resolve())
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
