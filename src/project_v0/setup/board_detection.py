from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import NamedTuple, Protocol, TypedDict

import cv2

from ..evaluation_protocol import sha256
from ..json_input import parse, read
from ..records import (
    BoardFile,
    BoardFrame,
    BoardGeometry,
    BoardImage,
    BoardReply,
    BoardRequest,
    DetectedBoardReceipt,
    FoundBoard,
    Image,
    Rect,
    Settings,
    StoredBoardReceipt,
)
from ..sink import SinkTracer
from . import EARLY_SECONDS

TAKES = "three frames of the first EARLY_SECONDS, or a stored board.json"
PRODUCES = "board geometry: board rectangle and exclusions"
LOOKAHEAD_SECONDS = EARLY_SECONDS
MODEL = "gpt-6.2-sol"
FRACTIONS = (0.03, 0.5, 0.92)
STDERR_LINES = 20
TIMEOUT_SECONDS = 180.0


class BoardFinder(Protocol):
    def __call__(self, frames: list[BoardFrame], /) -> FoundBoard: ...


class CodexItem(TypedDict, total=False):
    type: str


class CodexEvent(TypedDict, total=False):
    type: str
    item: CodexItem


class BoardResponse(TypedDict):
    board: Rect
    exclude: list[Rect]


def validate_geometry(entry: BoardGeometry, size: tuple[int, int]) -> BoardGeometry:
    width, height = size
    if not isinstance(entry, dict) or entry.get("size") != [width, height]:
        raise ValueError("Detected board size differs from supplied source")
    if not isinstance(entry.get("exclude"), dict):
        raise ValueError("Detected board needs an exclusion map")
    for box in [entry.get("board"), *entry["exclude"].values()]:
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(v) is not int for v in box)
        ):
            raise ValueError("Board rectangles must be integer half-open xyxy")
        if not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height:
            raise ValueError("Detected board rectangle outside source")
    from ..board_understanding.ink_extraction import board_mask

    if cv2.countNonZero(board_mask(entry)) == 0:
        raise ValueError("Board exclusions remove all writable pixels")
    return entry


def private_codex_home() -> Path:
    pointer = Path("/workspace/.cloud-tools/codex-private-home-path")
    if pointer.is_file():
        home = Path(pointer.read_text().strip()).resolve(strict=True)
    else:
        home = (
            Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
            .expanduser()
            .resolve(strict=True)
        )
    if not home.is_dir() or not os.access(home, os.W_OK):
        raise ValueError(
            "Codex home must be writable; authenticate with codex login first"
        )
    return home


def require_image_only_response(events: str) -> None:
    for line in events.splitlines():
        event = parse(line, CodexEvent)
        if event.get("type", "").startswith("item."):
            if event.get("item", {}).get("type") not in {"agent_message", "reasoning"}:
                raise ValueError(
                    "Board detection attempted to use information beyond the attached video frames"
                )


def frame_positions(span: int) -> list[int]:
    return sorted({min(span - 1, math.floor(span * f)) for f in FRACTIONS})


def png(image: Image) -> bytes:
    encoded, data = cv2.imencode(".png", image)
    if not encoded:
        raise ValueError("Cannot encode board detection frame")
    return data.tobytes()


class Asked(NamedTuple):
    reply: BoardReply
    events: list[str]
    status: int
    timed_out: bool


def ask(request: BoardRequest, home: Path, tracer: SinkTracer) -> Asked:
    rect = {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}
    schema = {
        "type": "object",
        "properties": {"board": rect, "exclude": {"type": "array", "items": rect}},
        "required": ["board", "exclude"],
        "additionalProperties": False,
    }
    executable = shutil.which("codex") or "/opt/codex/bin/codex"
    with tempfile.TemporaryDirectory(prefix="project_v0-board-request-") as temporary:
        folder = Path(temporary)
        schema_path = folder / "schema.json"
        schema_path.write_text(json.dumps(schema))
        result_path = folder / "response.json"
        command = [
            executable,
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--json",
            "--model",
            request.model,
            "--ignore-user-config",
            "--ignore-rules",
            "--disable",
            "apps",
            "--disable",
            "plugins",
            "--disable",
            "browser_use",
            "--disable",
            "computer_use",
            "--disable",
            "multi_agent_v2",
            "--disable",
            "shell_tool",
            "--disable",
            "unified_exec",
            "--disable",
            "multi_agent",
            "--disable",
            "image_generation",
            "--disable",
            "view_image",
            "-c",
            'service_tier="default"',
            "-c",
            'web_search="disabled"',
            "--output-schema",
            str(schema_path),
            "--output-last-message",
            str(result_path),
        ]
        for image in request.images:
            path = folder / image.name
            path.write_bytes(image.png)
            command += ["--image", str(path)]
        command += ["--", request.prompt]
        working = folder / "request"
        working.mkdir()
        events: list[str] = []
        expired = threading.Event()
        with (folder / "stderr.log").open("w+b") as errors:
            process = subprocess.Popen(
                command,
                cwd=working,
                env={**os.environ, "CODEX_HOME": str(home)},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=errors,
            )

            def expire() -> None:
                expired.set()
                process.kill()

            timer = threading.Timer(TIMEOUT_SECONDS, expire)
            timer.start()
            try:
                assert process.stdout is not None, "made with stdout=PIPE"
                for raw in process.stdout:
                    line = raw.decode(errors="replace")
                    events.append(line)
                    tracer.board_event(line)
                status = process.wait()
            finally:
                timer.cancel()
                process.kill()
                process.wait()
            errors.seek(0)
            error_text = errors.read().decode(errors="replace")
        response = (
            result_path.read_bytes().decode(errors="replace")
            if result_path.is_file()
            else ""
        )
    return Asked(BoardReply(response, error_text), events, status, expired.is_set())


def detect_board(
    frames: list[BoardFrame],
    size: tuple[int, int],
    settings: Settings,
    tracer: SinkTracer,
) -> FoundBoard:
    width, height = size
    images = [BoardImage(frame.number, png(frame.image)) for frame in frames]
    prompt = (
        f"Locate the fixed lecture-camera whiteboard in these {len(images)} frames. "
        f"All attached images have storage size {width}x{height}. "
        "Return integer half-open [x1,y1,x2,y2] STORAGE PIXEL coordinates. "
        "board encloses the entire usable board surface. exclude lists static "
        "fixtures, rails, marker trays, logos or board-frame strips within it. "
        "Exclude no writing and no people: people move. Keep the full board even "
        "if empty or partly occluded. Do not identify active writing or crop to content. "
        "Infer only from attached images. Do not use tools or inspect files. "
        "Return only the schema JSON."
    )
    request = BoardRequest(images, prompt, settings.get("board_model", MODEL))
    home = private_codex_home()
    tracer.board_request(request)
    asked = ask(request, home, tracer)
    tracer.board_reply(asked.reply)
    if asked.timed_out or asked.status:
        last = "\n".join(asked.reply.errors.splitlines()[-STDERR_LINES:])
        cause = (
            f"timed out after {TIMEOUT_SECONDS:g} s"
            if asked.timed_out
            else f"exit status {asked.status}"
        )
        raise RuntimeError(
            f"Automatic board detection failed ({cause}); codex stderr ends:\n"
            f"{last}\nFor device login use this same private CODEX_HOME: {home}"
        )
    events = "".join(asked.events)
    require_image_only_response(events)
    response = parse(asked.reply.response, BoardResponse)
    entry: BoardGeometry = {
        "size": [width, height],
        "board": response["board"],
        "exclude": {f"static_{i}": box for i, box in enumerate(response["exclude"])},
    }
    validate_geometry(entry, size)
    receipt: DetectedBoardReceipt = {
        "source": "codex_sparse_frames",
        "model": request.model,
        "fresh_inference": True,
        "frame_indices": [frame.number for frame in frames],
        "image_sha256": {
            image.name: hashlib.sha256(image.png).hexdigest() for image in images
        },
        "response_sha256": hashlib.sha256(asked.reply.response.encode()).hexdigest(),
        "events_sha256": hashlib.sha256(events.encode()).hexdigest(),
    }
    return FoundBoard(entry, receipt)


def stored_board(path: Path, size: tuple[int, int]) -> FoundBoard:
    board = read(path, BoardFile)
    geometry = board["geometry"]
    if geometry["size"] != list(size):
        raise ValueError("Stored board.json is for a different frame size")
    validate_geometry(geometry, size)
    receipt: StoredBoardReceipt = {
        "stored_board_json": str(path),
        "sha256": sha256(path),
        "stored_source_sha256": board["source_sha256"],
    }
    return FoundBoard(geometry, receipt)
