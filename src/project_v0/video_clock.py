from fractions import Fraction
from typing import Literal, NotRequired, TypedDict

from .records import FrameClock


class ProbeSideData(TypedDict, total=False):
    rotation: int


class ProbeStream(TypedDict):
    width: int
    height: int
    avg_frame_rate: NotRequired[str]
    r_frame_rate: str
    time_base: str
    nb_read_frames: str
    sample_aspect_ratio: NotRequired[str]
    side_data_list: NotRequired[list[ProbeSideData]]


class ProbeFrame(TypedDict):
    best_effort_timestamp: int


class ProbeDocument(TypedDict):
    streams: list[ProbeStream]
    frames: list[ProbeFrame]


def frame_clock(
    metadata: ProbeStream, rows: list[ProbeFrame], *, require_constant: bool = False
) -> tuple[float, FrameClock]:
    if not rows:
        raise ValueError("Video has no decoded presentation timestamps")
    time_base = Fraction(metadata["time_base"])
    ticks = [int(r["best_effort_timestamp"]) for r in rows]
    if any(b <= a for a, b in zip(ticks, ticks[1:], strict=False)):
        raise ValueError("Decoded presentation timestamps are not strictly increasing")
    candidates: set[Fraction] = set()
    name: Literal["avg_frame_rate", "r_frame_rate"]
    for name in ("avg_frame_rate", "r_frame_rate"):
        value = Fraction(metadata.get(name, "0/1"))
        if value > 0:
            candidates.update((value, value / 2, value * 2))
    if len(ticks) > 1:
        deltas = [b - a for a, b in zip(ticks, ticks[1:], strict=False)]
        if min(deltas) == max(deltas):
            candidates.add(1 / (deltas[0] * time_base))
    if not candidates:
        raise ValueError("Cannot establish a positive frame clock")

    def deviation(rate: Fraction) -> float:
        return max(
            abs(float((tick - ticks[0]) * time_base) - i / float(rate))
            for i, tick in enumerate(ticks)
        )

    rate = min(
        candidates,
        key=lambda r: (
            deviation(r),
            abs(float(r) - float(Fraction(metadata["r_frame_rate"]))),
        ),
    )
    error = deviation(rate)
    tolerance = max(0.001, float(time_base) * 2)
    constant = error <= tolerance
    if not constant:
        if require_constant:
            raise ValueError(
                f"Variable/irregular source frame clock: maximum CFR deviation {error:.6f}s exceeds {tolerance:.6f}s"
            )
        differences = sorted(b - a for a, b in zip(ticks, ticks[1:], strict=False))
        typical = float(differences[len(differences) // 2] * time_base)
        rate = min(
            candidates,
            key=lambda r: (
                abs(1 / float(r) - typical),
                abs(float(r) - float(Fraction(metadata["r_frame_rate"]))),
                str(r),
            ),
        )
        error = deviation(rate)
    timestamps = [float((tick - ticks[0]) * time_base) for tick in ticks]
    return float(rate), {
        "basis": "Complete decoded PTS audit; actual source-relative timestamps retained",
        "constant_rate": constant,
        "timestamps_seconds": timestamps,
        "controller_clock": "Frame-index controller at declared nominal rate; does not resample the supplied source",
        "rate": str(rate),
        "time_base": str(time_base),
        "frames": len(ticks),
        "first_pts": ticks[0],
        "max_grid_error_seconds": error,
        "tolerance_seconds": tolerance,
    }
