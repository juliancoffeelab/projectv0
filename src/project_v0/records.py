from __future__ import annotations

from typing import Literal, NamedTuple, NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray

type Image = NDArray[np.uint8]
"""A BGR frame, `(height, width, 3)`."""
type Mask = NDArray[np.uint8]
"""A single-channel 0/255 (or 0/1 where said) mask, `(height, width)`."""
type Rect = list[int]
"""Integer `[x1, y1, x2, y2]` as stored in JSON records."""
type FloatRect = list[float]
"""`[x1, y1, x2, y2]` that may be fractional (interpolated or scaled)."""
type Box = tuple[int, int, int, int]
"""Integer `(x1, y1, x2, y2)` the planner computes with; JSON writes it as a list."""
type FloatBox = tuple[float, float, float, float]
"""`(x1, y1, x2, y2)` the planner computes with that may be fractional (fitted
or interpolated views); an integer `Box` is one too. JSON writes it as a list."""
type HandPoint = list[float]
"""`[x, y, confidence]` of one hand, display pixels (x scaled to source)."""


class FrameClock(TypedDict):
    basis: str
    constant_rate: bool
    timestamps_seconds: list[float]
    controller_clock: str
    rate: str
    time_base: str
    frames: int
    first_pts: int
    max_grid_error_seconds: float
    tolerance_seconds: float


class VideoInfo(TypedDict):
    id: str
    path: str
    sha256: str
    width: int
    height: int
    sample_aspect_ratio: float
    fps: float
    frames: int
    frame_clock: FrameClock


type Audio = NDArray[np.int16]
"""Signed 16-bit samples, `(samples, channels)`, channels interleaved."""


class AudioFormat(NamedTuple):
    rate: int
    channels: int


class SourceFrame(NamedTuple):
    number: int
    seconds: float
    image: Image


class HeldFrame(NamedTuple):
    image: Image
    audio: Audio


class OutputFrame(NamedTuple):
    seconds: float
    image: Image
    audio: Audio


class Settings(TypedDict, total=False):
    board_model: str
    board_json: str
    pose_backend: str
    detector_stride: int
    trail_seconds: float
    smoothing: str
    head_rule: str
    transition_seconds: float
    presenter_absence_seconds: float


class BoardGeometry(TypedDict):
    size: list[int]
    board: Rect
    exclude: dict[str, Rect]


class StoredBoardReceipt(TypedDict):
    stored_board_json: str
    sha256: str
    stored_source_sha256: str


class DetectedBoardReceipt(TypedDict):
    source: str
    model: str
    fresh_inference: bool
    frame_indices: list[int]
    image_sha256: dict[str, str]
    response_sha256: str
    events_sha256: str


type BoardReceipt = StoredBoardReceipt | DetectedBoardReceipt


class BoardFrame(NamedTuple):
    number: int
    image: Image


class BoardImage(NamedTuple):
    number: int
    png: bytes

    @property
    def name(self) -> str:
        return f"frame-{self.number:08d}.png"


class BoardRequest(NamedTuple):
    images: list[BoardImage]
    prompt: str
    model: str


class BoardReply(NamedTuple):
    response: str
    errors: str


class FoundBoard(NamedTuple):
    geometry: BoardGeometry
    receipt: BoardReceipt


class BoardFile(TypedDict):
    source_sha256: str
    geometry: BoardGeometry
    receipt: BoardReceipt


Detection = TypedDict(
    "Detection", {"box": FloatRect, "class": str, "confidence": float}
)
"""One head/hand detector box, display pixels (`class` is a keyword)."""


class BodyBox(TypedDict):
    box: FloatRect


class DetectorSample(NamedTuple):
    mask: NDArray[np.uint8]
    """The person mask, bit-packed; `shape` (rows, columns) when unpacked."""
    shape: tuple[int, int]
    centre: NDArray[np.float64] | None
    """`[x, y]` centroid of the mask, mask pixels; None for an empty mask."""
    body: BodyBox | None
    head: Detection | None
    """Display pixels."""
    hands: list[HandPoint]


class DetectorSamples(TypedDict):
    heads: list[Detection | None]
    hands: list[list[HandPoint]]


class DetectorEvidence(TypedDict):
    backend: str
    device: str
    detector_stride: int
    frames: int
    detector_frames: int
    mask_frames: int
    head_frames: int
    hand_frames: int
    model_sha256: dict[str, str]
    seconds: float
    input_size: list[int]


class PresenterRow(TypedDict):
    frame: int
    body: FloatRect | None
    head: NotRequired[FloatRect]


class Face(TypedDict):
    box: Box
    observed: bool
    points: list[list[float]]
    side_prediction_pixels: float
    detection: NotRequired[Detection | None]


class InkRow(TypedDict):
    part_frame: int
    lecture_frame: int
    source_seconds: float
    frame_decoded: bool
    pose_available: bool
    ink_boxes: list[Rect]
    active_boxes: list[Rect]


class SectionRecord(TypedDict):
    id: int
    bbox: Rect
    observed: bool


class ActiveSectionRecord(TypedDict):
    id: int
    bbox: Rect
    observed: bool
    cluster_ids: list[int]


class ClusterRecord(TypedDict):
    id: int
    bbox: Rect
    active_box_indices: list[int]
    last_growth_frame: int | None
    section_id: int | None


class SectionsRow(TypedDict):
    part_frame: int
    lecture_frame: int
    ink_boxes: list[Rect]
    active_boxes: list[Rect]
    sections: list[SectionRecord]
    active_clusters: list[ClusterRecord]
    latest_active_cluster_id: int | None
    active_sections: list[ActiveSectionRecord]
    latest_active_section_id: int | None


class Measurement(TypedDict):
    frame: int
    ink_coverage: float
    presenter_overlap: float


class ActivityEvidence(TypedDict):
    source_index: int
    bbox: Rect
    status: str
    reason: str
    anchor_frame: int
    measurements: list[Measurement]
    occluded_frames: list[int]
    missing_presenter_frames: list[int]
    past_end_frames: list[int]


class ConfirmedRow(SectionsRow):
    active_boxes_original: list[Rect]
    activity_evidence: list[ActivityEvidence]


class CropRequest(TypedDict):
    source_frame: int
    lecture_frame: int
    seconds: float
    crop: FloatBox
    """Integer after the virtual camera (`Decision`)."""
    presenter: Box | None
    presenter_presumed_absent: bool
    board_target: FloatBox
    presenter_visibility: str
    presenter_overlap_fraction: float | None
    panel: bool
    panel_side: Literal["left", "right"] | None
    face: Box | None
    panel_head: FloatBox | None
    face_points: list[list[float]]
    face_observed: bool
    head_detection: Detection | None
    head_source: str
    face_overlap_fraction: float | None
    active_region: FloatBox | None
    active_section_id: int | None


class Decision(CropRequest):
    requested_crop: FloatBox
    panel_spaces: list[int]


class View(TypedDict):
    role: Literal["material", "presenter"]
    source: FloatRect
    destination: FloatRect


class TraceFrame(TypedDict):
    source_frame: int
    views: list[View]
    output_occluders: NotRequired[list[FloatRect]]
    """Output-frame boxes other systems may declare; project_v0 writes none."""


class StageSeconds(TypedDict):
    decode: float
    detector: float
    waiting: float
    warm_up: float
    presenter: float
    ink_activity: float
    sections: float
    confirmation: float
    framing: float
    trace: float
    take: float
    compose: float
    sink: float
    wall: float


class Observations(TypedDict):
    pose: DetectorEvidence
    stage_seconds: StageSeconds
    frames: int
    active_frames: int
    head_frames: int
    lookahead: int
    """Frames the source is ahead of a frame's output, at most, after the
    warm-up: the output of frame i comes before frame `max(i, warm_up) +
    lookahead` is taken."""
    warm_up: int
    """Frames of the warm-up."""


class Statistics(TypedDict):
    median: float
    p95: float
    max: float


class Bucket(Statistics):
    start: float
    frames: int


class Series(TypedDict):
    whole: Statistics
    buckets: list[Bucket]


class MeasurementsFile(TypedDict):
    frames: int
    outputs: int
    stopped: bool
    first_output: float | None
    delay: Series
    source_lag: Series
    decoder_late: int
    stage_seconds: StageSeconds
    peak_memory_bytes: int


class ObservationsFile(Observations):
    native_sha256: dict[str, str]
    algorithm_sha256: dict[str, str]
    boundary: str


class Lookahead(TypedDict):
    frames: int
    """Frames the source is ahead of a frame's output, at most, after the warm-up."""
    warm_up_frames: int
    """Frames of the warm-up: no output before the source has handed them out."""
    pixel_activity_seconds: list[int]
    persistence_seconds: list[int]
    background: str
    head_scale: str
    transition_seconds: float


class Provenance(TypedDict, total=False):
    input_contract: str
    fresh_video_processing: bool
    source_identity_verified: bool
    source_identity_basis: str
    variant: str
    pose_backend: str
    board_activity_inference: bool
    fresh_pose_inference: bool
    board_detection: BoardReceipt
    observations: ObservationsFile
    decisions_sha256: str
    runtime_code_sha256: dict[str, str]
    processing_internals: list[str]
    lookahead: Lookahead
    processor_sha256: str
    replanned_from: str


class Trace(TypedDict):
    schema: str
    coordinates: str
    system: str
    source: VideoInfo
    output_size: list[int]
    output_fps: float
    frames: list[TraceFrame]
    provenance: Provenance


class CheckpointExecution(TypedDict):
    started_at_utc: str
    settings: Settings
    processing: str


class RunExecution(TypedDict):
    started_at_utc: str
    wall_seconds: float
    settings: Settings
    adapter_runtime_sha256: str
    producer_python_sha256: dict[str, str]
    processing: str


class CropResult(TypedDict):
    schema: str
    system: str
    complete: bool
    videos: list[Trace]
    execution: CheckpointExecution | RunExecution
