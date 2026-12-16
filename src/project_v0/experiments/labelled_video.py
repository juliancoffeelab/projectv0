from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from ..evaluation_protocol import sha256
from ..framing.crop_planner import (
    TRAIL_SECONDS,
    TRAIL_SNAP,
    InkKey,
    active_section,
    rectangle,
    remember_ink,
    trail_hull,
)
from ..json_input import read, read_lines
from ..records import Box, ConfirmedRow, Decision, DetectorSamples
from .render import encode
from .retry_planning import StoredRun, stored_run

FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

type Color = tuple[int, int, int]
"""BGR."""


class OverlayReceipt(TypedDict):
    video: str
    frames: int


C: dict[str, Color] = {
    "board": (60, 220, 60),
    "presenter": (0, 140, 255),
    "head": (255, 60, 255),
    "hands": (0, 230, 255),
    "sections": (200, 200, 200),
    "active": (255, 140, 0),
    "ink": (40, 40, 255),
    "request": (255, 255, 0),
    "crop": (255, 255, 255),
    "snapped": (180, 120, 255),
}


def legend(
    trail_seconds: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32 | np.float64]]:
    rows = [
        ("board", "дошка", "line"),
        ("presenter", "доповідач", "fill"),
        ("head", "голова", "line"),
        ("hands", "руки", "line"),
        ("sections", "секції (активна — синя)", "line"),
        ("ink", f"нові написи ({trail_seconds:g} с)", "line"),
        ("snapped", "сусідні блоки", "line"),
        ("request", "запит планувальника", "dash"),
        ("crop", "кадр (результат)", "crop"),
    ]
    font = ImageFont.truetype(FONT, 30)
    rowh, w = 44, 470
    img = Image.new("RGBA", (w, rowh * len(rows) + 24), (20, 20, 20, 210))
    d = ImageDraw.Draw(img)
    for i, (key, label, kind) in enumerate(rows):
        b, g, r = C[key]
        y = 10 + i * rowh
        if kind == "fill":
            d.rectangle([14, y + 8, 64, y + 34], fill=(r, g, b, 150))
        elif kind == "dash":
            for x in range(14, 64, 14):
                d.line([x, y + 21, x + 8, y + 21], fill=(r, g, b, 255), width=4)
        elif kind == "crop":
            d.rectangle([14, y + 8, 64, y + 34], outline=(0, 0, 0, 255), width=10)
            d.rectangle([16, y + 10, 62, y + 32], outline=(255, 255, 255, 255), width=6)
        elif key == "sections":
            d.rectangle([14, y + 8, 38, y + 34], outline=(r, g, b, 255), width=3)
            bb, gg, rr = C["active"]
            d.rectangle([42, y + 8, 64, y + 34], outline=(rr, gg, bb, 255), width=6)
        else:
            d.rectangle([14, y + 8, 64, y + 34], outline=(r, g, b, 255), width=5)
        d.text((80, y + 4), label, font=font, fill=(240, 240, 240, 255))
    a = np.array(img)
    return a[:, :, [2, 1, 0]].astype(np.float32), a[:, :, 3:4].astype(np.float32) / 255


class Canvas:
    def __init__(self, width: int, height: int) -> None:
        self.W, self.H = width, height
        self.font = ImageFont.truetype(FONT, 28)
        self.tabs: dict[str, NDArray[np.uint8]] = {}

    def tab(
        self,
        img: MatLike,
        text: str,
        x: float,
        y: float,
        color: Color = (255, 255, 255),
    ) -> None:
        t: Image.Image | NDArray[np.uint8]
        if text not in self.tabs:
            w = int(self.font.getlength(text)) + 16
            t = Image.new("RGB", (w, 38), (15, 15, 15))
            ImageDraw.Draw(t).text((8, 3), text, font=self.font, fill=color[::-1])
            self.tabs[text] = np.array(t)[:, :, ::-1]
        t = self.tabs[text]
        x = max(0, min(self.W - t.shape[1], int(x)))
        y = max(0, min(self.H - t.shape[0], int(y)))
        img[y : y + t.shape[0], x : x + t.shape[1]] = t

    def dashed(
        self,
        img: MatLike,
        b: Sequence[float],
        key: str,
        t: int,
        dash: int = 22,
        gap: int = 14,
    ) -> None:
        x1, y1, x2, y2 = (round(v) for v in b)
        x2, y2 = min(self.W - 2, x2), min(self.H - 2, y2)
        x1, y1 = max(1, x1), max(1, y1)
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)]
        for (ax, ay), (bx, by) in zip(corners, corners[1:], strict=False):
            length = max(abs(bx - ax), abs(by - ay))
            for s0 in range(0, length, dash + gap):
                s1 = min(length, s0 + dash)
                n = max(1, length)
                p = (ax + (bx - ax) * s0 // n, ay + (by - ay) * s0 // n)
                q = (ax + (bx - ax) * s1 // n, ay + (by - ay) * s1 // n)
                cv2.line(img, p, q, C[key], t, cv2.LINE_AA)

    def rect(self, img: MatLike, b: Sequence[float] | None, key: str, t: int) -> None:
        if b is None:
            return
        x1, y1, x2, y2 = (round(v) for v in b)
        corner = (min(self.W - 1, x2), min(self.H - 1, y2))
        cv2.rectangle(img, (x1, y1), corner, C[key], t, cv2.LINE_AA)


def frames(run: StoredRun, cap: cv2.VideoCapture) -> Iterator[MatLike]:
    work, src = run.work, run.video_info
    W, H, fps, stride = src["width"], src["height"], src["fps"], run.stride
    trail_seconds = float(run.settings.get("trail_seconds", TRAIL_SECONDS))
    board = run.geometry["board"]
    yolo = read(work / "yolo-heads.json", DetectorSamples)
    masks = np.load(work / "yolo-masks.npz")
    mshape: tuple[int, ...]
    packed: NDArray[np.uint8]
    mshape, packed = tuple(masks["shape"]), masks["masks"]
    sections = read_lines(work / "sections.jsonl.gz", ConfirmedRow)
    plan = read_lines(work / "decisions.jsonl", Decision)
    if not len(sections) == len(plan) == src["frames"]:
        raise ValueError("Stored sections and decisions must cover every frame")
    leg, alpha = legend(trail_seconds)
    canvas = Canvas(W, H)
    recent: dict[InkKey, float] = {}
    for i in range(src["frames"]):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Source ended at frame {i}")
        row, dec = sections[i], plan[i]
        region = active_section(row, W, H)
        remember_ink(recent, row, region, i / fps, trail_seconds, W, H)
        trail: list[Box]
        snapped: list[Box]
        trail, snapped = [], []
        if recent:
            ink = [rectangle(b, W, H) for b in row.get("ink_boxes", [])]
            items = [(t, *key) for key, t in recent.items()]
            section, trail, snapped, _ = trail_hull(items, ink, TRAIL_SNAP)
        k = min(i // stride, len(packed) - 1)
        mask = np.unpackbits(packed[k])[: mshape[0] * mshape[1]].reshape(mshape)
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        tint = frame.copy()
        tint[mask] = C["presenter"]
        frame = cv2.addWeighted(tint, 0.38, frame, 0.62, 0)
        for s in row.get("sections", []):
            canvas.rect(frame, s["bbox"], "sections", 2)
        if recent:
            canvas.rect(frame, section, "active", 6)
        canvas.rect(frame, board, "board", 4)
        for b in snapped:
            canvas.rect(frame, b, "snapped", 4)
        for b in trail:
            canvas.rect(frame, b, "ink", 4)
        head = yolo["heads"][k]
        canvas.rect(frame, head and head["box"], "head", 5)
        if head and dec["panel"]:
            x, y = head["box"][0], head["box"][1] - 40
            canvas.tab(frame, "панель", x, y, C["head"])
        for x, y, *_ in yolo["hands"][k] or []:
            canvas.rect(frame, (x - 30, y - 30, x + 30, y + 30), "hands", 4)
        cx1, cy1, cx2, cy2 = (round(v) for v in dec["crop"])
        inside = frame[cy1:cy2, cx1:cx2].copy()
        frame = (frame * 0.48).astype(np.uint8)
        frame[cy1:cy2, cx1:cx2] = inside
        corner = (min(W - 1, cx2), min(H - 1, cy2))
        cv2.rectangle(frame, (cx1, cy1), corner, (0, 0, 0), 12)
        cv2.rectangle(frame, (cx1, cy1), corner, C["crop"], 8)
        rq = dec["requested_crop"]
        canvas.dashed(frame, rq, "request", 3)
        canvas.tab(frame, "КАДР", cx1 + 8, cy1 + 8)
        canvas.tab(frame, "запит", rq[2] - 110, rq[3] - 48, C["request"])
        lh, lw = leg.shape[:2]
        y0, x0 = H - lh - 30, 20
        roi = frame[y0 : y0 + lh, x0 : x0 + lw].astype(np.float32)
        frame[y0 : y0 + lh, x0 : x0 + lw] = (leg * alpha + roi * (1 - alpha)).astype(
            np.uint8
        )
        yield frame
    if cap.read()[0]:
        raise ValueError("Source has extra frames")


def draw_overlay(work: Path, output: Path) -> OverlayReceipt:
    run = stored_run(work)
    src = run.video_info
    video = Path(src["path"])
    if sha256(video) != src["sha256"]:
        raise ValueError("Source video differs from the run")
    cap = cv2.VideoCapture(str(video))
    try:
        encode(
            frames(run, cap), (src["width"], src["height"]), src["fps"], video, output
        )
    finally:
        cap.release()
    return {"video": str(output), "frames": src["frames"]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(draw_overlay(args.work.resolve(), args.output.resolve())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
