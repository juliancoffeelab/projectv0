from __future__ import annotations

import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Literal, NamedTuple, override

from cv2.typing import MatLike

from .board_understanding.board_sections import Sections
from .board_understanding.ink_extraction import board_mask
from .board_understanding.ink_pass import (
    SMALL,
    Activity,
    InkFrame,
    InkInput,
    InkPart,
    Keep,
)
from .board_understanding.writing_confirmation import (
    CheckInput,
    Checks,
    Confirmation,
    ConfirmationInput,
    PersistenceSample,
)
from .framing.crop_planner import CropPlanner, PlannerInput
from .framing.frame_composition import compose, composition_views, layout
from .framing.virtual_camera import VirtualCamera
from .perception.detector import (
    Detector,
    DetectorThread,
    YoloDetector,
    require_runtime,
)
from .perception.interpolation import (
    Faces,
    People,
    Person,
    PresenterInput,
    Samples,
    Span,
    box_at,
    guide_at,
    hands_at,
)
from .perception.presenter_mask import PresenterMask, shrink, small_size
from .records import (
    BoardFrame,
    BoardGeometry,
    BodyBox,
    ConfirmedRow,
    Decision,
    Detection,
    DetectorSample,
    Face,
    FloatRect,
    FoundBoard,
    Image,
    InkRow,
    Observations,
    OutputFrame,
    PresenterRow,
    Rect,
    SectionsRow,
    Settings,
    SourceFrame,
    StageSeconds,
)
from .settings import PlannerSettings, checked, planner_settings
from .setup import EARLY_SECONDS
from .setup.board_detection import BoardFinder, detect_board, stored_board
from .setup.warm_up import Setup, SetupInput
from .sink import Sink, SinkTracer
from .source import Source
from .stepping import Chain, Pairs, Stepper

DETECTOR_SLACK = 30
WARM_UP_DETECTOR_SLACK = 240
MARGIN = DETECTOR_SLACK + 1


type Planner = Stepper[PlannerInput, Decision]


def planner(
    geometry: BoardGeometry, size: tuple[int, int], fps: float, chosen: PlannerSettings
) -> Planner:
    width, height = size
    x1, y1, x2, y2 = geometry["board"]
    return Chain(
        CropPlanner(
            board=(x1, y1, x2, y2),
            width=width,
            height=height,
            presenter_size=[1920, 1080],
            fps=fps,
            offset=0,
            presenter_absence_seconds=chosen.presenter_absence_seconds,
            head_source=chosen.head_source,
            trail_seconds=chosen.trail_seconds,
            head_rule=chosen.head_rule,
        ),
        VirtualCamera(fps, chosen.transition_seconds, method=chosen.smoothing),
    )


type Stage = Literal[
    "decode",
    "waiting",
    "warm_up",
    "presenter",
    "ink_activity",
    "sections",
    "confirmation",
    "framing",
    "trace",
    "take",
    "compose",
    "sink",
]


class Timer:
    def __init__(self) -> None:
        self.started = self.mark = time.monotonic()
        self.seconds: StageSeconds = {
            "decode": 0.0,
            "detector": 0.0,
            "waiting": 0.0,
            "warm_up": 0.0,
            "presenter": 0.0,
            "ink_activity": 0.0,
            "sections": 0.0,
            "confirmation": 0.0,
            "framing": 0.0,
            "trace": 0.0,
            "take": 0.0,
            "compose": 0.0,
            "sink": 0.0,
            "wall": 0.0,
        }

    def charge(self, stage: Stage) -> None:
        now = time.monotonic()
        self.seconds[stage] += now - self.mark
        self.mark = now

    def done(self, detector: float) -> StageSeconds:
        self.seconds["detector"] = detector
        self.seconds["wall"] = time.monotonic() - self.started
        return self.seconds


class Downstream:
    def __init__(
        self,
        found: FoundBoard,
        empty: Image,
        source: Source,
        tracer: SinkTracer,
        timer: Timer,
        chosen: PlannerSettings,
        ready: list[Decision],
    ) -> None:
        geometry, fps = found.geometry, source.fps
        self.size, self.sar = source.size, source.sample_aspect_ratio
        self.tracer, self.timer, self.ready = tracer, timer, ready
        board = board_mask(geometry)
        segment = PresenterMask(board, empty, scale=SMALL)
        self.ink = InkPart(segment, board, fps)
        self.activity = Activity(segment, board, fps)
        self.sections = Sections(geometry, fps)
        self.checks = Checks(fps)
        self.confirmation = Confirmation(geometry, fps)
        self.planner = planner(geometry, self.size, fps, chosen)
        self.to_check: Pairs[list[Rect], FloatRect | None] = Pairs()
        self.to_confirm: Pairs[SectionsRow, list[PersistenceSample]] = Pairs()
        self.to_face: Pairs[PresenterRow, Face | None] = Pairs()
        self.to_plan: Pairs[ConfirmedRow, tuple[PresenterRow, Face | None]] = Pairs()
        self.sent = self.active_frames = self.head_frames = 0

    def lookahead(self, detection: int, faces: int) -> int:
        ink = detection + self.ink.lookahead
        people = detection + People.lookahead
        checks = max(ink, people) + self.checks.lookahead
        sections = ink + self.activity.lookahead + self.sections.lookahead
        confirmed = max(checks, sections) + self.confirmation.lookahead
        return max(confirmed, people + faces) + self.planner.lookahead

    def ink_input(self, item: InkInput) -> None:
        self.ink_frames(self.ink.tick(item))

    def ink_frames(self, frames: list[InkFrame]) -> None:
        self.timer.charge("ink_activity")
        self.check(self.to_check.add([f.ink_boxes for f in frames], []))
        rows: list[InkRow] = []
        for item in frames:
            rows += self.activity.tick(item)
        self.timer.charge("ink_activity")
        self.ink_rows(rows)

    def ink_rows(self, rows: list[InkRow]) -> None:
        for row in rows:
            self.tracer.ink_row(row)
            self.timer.charge("trace")
            if (row["lecture_frame"] + 1) % 300 == 0:
                print(
                    f"Activity: {row['lecture_frame'] + 1} frames",
                    file=sys.stderr,
                    flush=True,
                )
            self.section_rows(self.sections.tick(row))

    def section_rows(self, rows: list[SectionsRow]) -> None:
        self.timer.charge("sections")
        for row in rows:
            self.tracer.section_row(row)
            self.timer.charge("trace")
        self.confirm(self.to_confirm.add(rows, []))

    def people(self, people: list[Person]) -> None:
        width, height = self.size
        sx, sy = width / 1920, height / 1080
        boxes: list[FloatRect | None] = []
        for person in people:
            self.tracer.presenter_row(person.row)
            box = person.envelope
            boxes.append(
                [v * (sx if j % 2 == 0 else sy) for j, v in enumerate(box)]
                if box
                else None
            )
        self.timer.charge("trace")
        self.check(self.to_check.add([], boxes))
        self.faced(self.to_face.add([p.row for p in people], []))

    def faces(self, faces: list[Face | None]) -> None:
        for face in faces:
            self.head_frames += face is not None and face["observed"]
        self.faced(self.to_face.add([], faces))

    def faced(self, pairs: list[tuple[PresenterRow, Face | None]]) -> None:
        self.plan(self.to_plan.add([], pairs))

    def check(self, pairs: list[tuple[list[Rect], FloatRect | None]]) -> None:
        samples: list[list[PersistenceSample]] = []
        for ink, people in pairs:
            samples += self.checks.tick(CheckInput(ink, people))
        self.checked(samples)

    def checked(self, samples: list[list[PersistenceSample]]) -> None:
        self.timer.charge("confirmation")
        self.confirm(self.to_confirm.add([], samples))

    def confirm(self, pairs: list[tuple[SectionsRow, list[PersistenceSample]]]) -> None:
        confirmed: list[ConfirmedRow] = []
        for row, samples in pairs:
            confirmed += self.confirmation.tick(ConfirmationInput(row, samples))
        self.timer.charge("confirmation")
        self.confirmed(confirmed)

    def confirmed(self, rows: list[ConfirmedRow]) -> None:
        for row in rows:
            self.tracer.confirmed_row(row)
            self.active_frames += row["latest_active_section_id"] is not None
        self.timer.charge("trace")
        self.plan(self.to_plan.add(rows, []))

    def plan(
        self, pairs: list[tuple[ConfirmedRow, tuple[PresenterRow, Face | None]]]
    ) -> None:
        decisions: list[Decision] = []
        for row, (person, face) in pairs:
            decisions += self.planner.tick(PlannerInput(row, person, face))
        self.decided(decisions)

    def decided(self, decisions: list[Decision]) -> None:
        for decision in decisions:
            views = composition_views(*layout(decision, self.sar))
            self.timer.charge("framing")
            self.tracer.decision(decision, views)
            self.ready.append(decision)
            self.sent += 1
            self.timer.charge("trace")
        self.timer.charge("framing")

    def finish(self) -> None:
        self.ink_frames(self.ink.finish())
        rows = self.activity.finish()
        self.timer.charge("ink_activity")
        self.ink_rows(rows)
        self.section_rows(self.sections.finish())
        self.checked(self.checks.finish())
        self.confirmed(self.confirmation.finish())
        self.decided(self.planner.finish())
        assert all(
            pairs.empty()
            for pairs in (self.to_check, self.to_confirm, self.to_face, self.to_plan)
        ), (
            "every block gives one output per frame, so at the end of the "
            "stream both sides of each pairing are used up"
        )


class DownstreamInput(NamedTuple):
    people: list[Person]
    faces: list[Face | None]
    inks: list[InkInput]


def body_of(sample: DetectorSample) -> BodyBox | None:
    return sample.body


def head_of(sample: DetectorSample) -> Detection | None:
    return sample.head


class Director(Stepper[SourceFrame, Decision]):
    def __init__(
        self,
        source: Source,
        detector: Detector,
        find_board: BoardFinder,
        chosen: PlannerSettings,
        tracer: SinkTracer,
        timer: Timer,
    ) -> None:
        self.source, self.tracer = source, tracer
        self.chosen, self.timer = chosen, timer
        self.stride = detector.stride
        self.warm_up = round(EARLY_SECONDS * source.fps)
        self.detector = DetectorThread(detector)
        self.samples: Samples[DetectorSample] = Samples(self.stride)
        self.people = People(source.size, detector.display_width, self.warm_up)
        self.faces = Faces(source.fps, *source.size, detector.display_width)
        self.keep = Keep(source.fps)
        self.small = small_size(source.size, SMALL)
        self.images: deque[tuple[Image | None, MatLike | None]] = deque()
        self.setup: Setup[DownstreamInput] = Setup(self.warm_up, source.fps, find_board)
        self.made: Downstream | None = None
        self.ready: list[Decision] = []
        self.received = self.taken = 0

    @property
    def down(self) -> Downstream:
        assert self.made is not None, (
            "the Downstream blocks are made when Setup first returns their "
            "inputs, at the end of the warm-up; asked earlier is a Director bug"
        )
        return self.made

    @override
    def tick(self, item: SourceFrame) -> list[Decision]:
        assert item.number == self.received, (
            "a source gives every frame once, in order, from 0; frame "
            f"{item.number} after {self.received} frames is a source bug"
        )
        self.receive(item.image)
        return self.decided()

    @override
    def finish(self) -> list[Decision]:
        if self.received == 0:
            raise ValueError("Cannot decode the first frame")
        self.detector.stop()
        spans: list[Span[DetectorSample]] = []
        while self.taken < self.received:
            spans += self.take_sample()
        spans += self.samples.finish()
        rest = self.presenter(spans, finish=True)
        self.feed(self.setup.finish())
        self.feed([rest])
        self.down.finish()
        assert self.down.sent == self.received, (
            "every block gives one output per frame, so each frame received "
            "gives one decision"
        )
        return self.decided()

    def decided(self) -> list[Decision]:
        out = list(self.ready)
        self.ready.clear()
        return out

    def receive(self, image: Image) -> None:
        index = self.received
        if index % self.stride == 0:
            self.detector.put(image)
        full, small = self.keep(index)
        self.images.append(
            (image if full else None, shrink(image, self.small) if small else None)
        )
        self.received += 1
        self.timer.charge("decode")
        spans: list[Span[DetectorSample]] = []
        while self.sample_due(index):
            spans += self.take_sample()
        down = self.presenter(spans, finish=False)
        self.feed(self.setup.tick(SetupInput(image, down)))

    def sample_due(self, index: int) -> bool:
        behind = index - self.taken
        if behind < DETECTOR_SLACK:
            return False
        if self.taken % self.stride != 0:
            return True
        warming_up = index < self.warm_up - 1
        return (
            not warming_up or behind >= WARM_UP_DETECTOR_SLACK or self.detector.ready()
        )

    def take_sample(self) -> list[Span[DetectorSample]]:
        sample: DetectorSample | None = None
        if self.taken % self.stride == 0:
            sample = self.detector.take()
            self.timer.charge("waiting")
            self.tracer.detector_sample(sample)
            self.timer.charge("trace")
        self.taken += 1
        return self.samples.tick(sample)

    def presenter(
        self, spans: list[Span[DetectorSample]], *, finish: bool
    ) -> DownstreamInput:
        people: list[Person] = []
        inks: list[InkInput] = []
        for span in spans:
            body, head = box_at(span, body_of), box_at(span, head_of)
            people += self.people.tick(PresenterInput(body, head))
            full, small = self.images.popleft()
            inks.append(InkInput(full, small, guide_at(span), hands_at(span)))
        if finish:
            people += self.people.finish()
        faces: list[Face | None] = []
        for person in people:
            faces += self.faces.tick(person.face)
        if finish:
            faces += self.faces.finish()
        self.timer.charge("presenter")
        return DownstreamInput(people, faces, inks)

    def feed(self, inputs: list[DownstreamInput]) -> None:
        if inputs and self.made is None:
            self.timer.charge("warm_up")
            self.tracer.board(self.setup.board)
            self.timer.charge("trace")
            self.made = Downstream(
                self.setup.board,
                self.setup.empty,
                self.source,
                self.tracer,
                self.timer,
                self.chosen,
                self.ready,
            )
            blocks = self.made.lookahead(self.samples.lookahead, self.faces.lookahead)
            self.lookahead = blocks + DETECTOR_SLACK
        for item in inputs:
            self.down.people(item.people)
            self.down.faces(item.faces)
            for ink in item.inks:
                self.down.ink_input(ink)

    def stop(self) -> None:
        self.detector.stop()


class RunResult(NamedTuple):
    observations: Observations
    board: FoundBoard


type Delivered = Callable[[int], None]
"""Called with a frame's number once `Sink.frame` has returned for it."""


def nothing(index: int) -> None:
    pass


def board_finder(
    settings: Settings, size: tuple[int, int], tracer: SinkTracer
) -> BoardFinder:
    if "board_json" in settings:
        stored = stored_board(Path(settings["board_json"]), size)

        def reuse(frames: list[BoardFrame], /) -> FoundBoard:
            return stored

        return reuse

    def detect(frames: list[BoardFrame], /) -> FoundBoard:
        return detect_board(frames, size, settings, tracer)

    return detect


def run(
    source: Source,
    sink: Sink,
    *,
    settings: Settings,
    detector_override: Detector | None = None,
    board_finder_override: BoardFinder | None = None,
    delivered: Delivered = nothing,
) -> RunResult:
    stride, backend = checked(settings)
    tracer = sink.get_tracer()
    detector: Detector
    if detector_override is None:
        require_runtime(backend)
        detector = YoloDetector(
            stride=stride,
            size=source.size,
            sample_aspect_ratio=source.sample_aspect_ratio,
        )
    else:
        detector = detector_override
    find_board = (
        board_finder(settings, source.size, tracer)
        if board_finder_override is None
        else board_finder_override
    )
    timer = Timer()
    director = Director(
        source, detector, find_board, planner_settings(settings), tracer, timer
    )
    sar = source.sample_aspect_ratio
    try:
        for decision in director.outputs(source.frames()):
            index = decision["source_frame"]
            held = source.take(index)
            timer.charge("take")
            image = compose(held.image, decision, sar)
            timer.charge("compose")
            if index == 0:
                tracer.first_frame(image)
                timer.charge("trace")
            sink.frame(OutputFrame(decision["seconds"], image, held.audio))
            timer.charge("sink")
            delivered(index)
        sink.end()
        timer.charge("sink")
    finally:
        director.stop()
    count = director.received
    down = director.down
    evidence = detector.evidence(count)
    observations: Observations = {
        "pose": evidence,
        "stage_seconds": timer.done(evidence["seconds"]),
        "frames": count,
        "active_frames": down.active_frames,
        "head_frames": down.head_frames,
        "lookahead": director.lookahead - DETECTOR_SLACK + MARGIN,
        "warm_up": director.warm_up,
    }
    tracer.observations(observations)
    tracer.end()
    return RunResult(observations, director.setup.board)
