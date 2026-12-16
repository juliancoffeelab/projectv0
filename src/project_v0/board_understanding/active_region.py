from __future__ import annotations

from dataclasses import dataclass

from ..records import (
    ActiveSectionRecord,
    BoardGeometry,
    ClusterRecord,
    Rect,
    SectionRecord,
)

TAKES = "active-ink boxes and board sections, every frame"
PRODUCES = "active clusters, active sections and the latest active section"
LOOKAHEAD_SECONDS = 0.0


def area(box: Rect) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(a: Rect, b: Rect) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def valid_active_box(box: Rect, geometry: BoardGeometry) -> bool:
    inside = intersection(box, geometry["board"]) - sum(
        intersection(box, excluded) for excluded in geometry["exclude"].values()
    )
    return area(box) > 0 and inside / area(box) >= 0.8


def nearby(a: Rect, b: Rect, distance: float) -> bool:
    dx = max(0, a[0] - b[2], b[0] - a[2])
    dy = max(0, a[1] - b[3], b[1] - a[3])
    return dx * dx + dy * dy <= distance * distance


def group_boxes(
    active_boxes: list[Rect], geometry: BoardGeometry
) -> list[tuple[Rect, list[int]]]:
    board = geometry["board"]
    width = board[2] - board[0]
    eligible = [
        i for i, box in enumerate(active_boxes) if valid_active_box(box, geometry)
    ]
    distance = 80 * width / 1405
    remaining = set(eligible)
    groups: list[tuple[Rect, list[int]]] = []
    while remaining:
        seed = remaining.pop()
        members = {seed}
        queue = [seed]
        while queue:
            current = queue.pop()
            for other in list(remaining):
                candidate = [active_boxes[i] for i in members | {other}]
                span_x = max(b[2] for b in candidate) - min(b[0] for b in candidate)
                span_y = max(b[3] for b in candidate) - min(b[1] for b in candidate)
                if (
                    nearby(active_boxes[current], active_boxes[other], distance)
                    and span_x <= 0.5 * width
                    and span_y <= 0.55 * (board[3] - board[1])
                ):
                    remaining.remove(other)
                    members.add(other)
                    queue.append(other)
        boxes = [active_boxes[i] for i in members]
        pad = round(14 * width / 1405)
        bbox = [
            max(board[0], min(b[0] for b in boxes) - pad),
            max(board[1], min(b[1] for b in boxes) - pad),
            min(board[2], max(b[2] for b in boxes) + pad),
            min(board[3], max(b[3] for b in boxes) + pad),
        ]
        groups.append((bbox, sorted(members)))
    return sorted(groups, key=lambda item: (item[0][0], item[0][1]))


@dataclass
class Cluster:
    id: int
    bbox: Rect
    active_box_indices: list[int]
    cells: set[tuple[int, int]]
    last_growth_frame: int | None
    section_id: int | None

    def record(self) -> ClusterRecord:
        return {
            "id": self.id,
            "bbox": self.bbox,
            "active_box_indices": self.active_box_indices,
            "last_growth_frame": self.last_growth_frame,
            "section_id": self.section_id,
        }


class ActiveClusterTracker:
    def __init__(self, geometry: BoardGeometry, fps: float, cell_size: int = 8) -> None:
        self.geometry = geometry
        self.cell_size = cell_size
        self.sample_frames = max(1, round(fps))
        self.last_sample = -self.sample_frames
        self.previous: list[Cluster] = []
        self.current: list[Cluster] = []
        self.latest_id: int | None = None
        self.next_id = 1

    def _cells(self, boxes: list[Rect], indices: list[int]) -> set[tuple[int, int]]:
        size = self.cell_size
        board = self.geometry["board"]
        excluded = self.geometry["exclude"].values()
        cells: set[tuple[int, int]] = set()
        for i in indices:
            x1, y1, x2, y2 = boxes[i]
            for cy in range(y1 // size, (y2 - 1) // size + 1):
                y = cy * size + size // 2
                for cx in range(x1 // size, (x2 - 1) // size + 1):
                    x = cx * size + size // 2
                    if (
                        board[0] <= x < board[2]
                        and board[1] <= y < board[3]
                        and all(
                            not (a <= x < c and b <= y < d) for a, b, c, d in excluded
                        )
                    ):
                        cells.add((cx, cy))
        return cells

    @staticmethod
    def _section(bbox: Rect, sections: list[SectionRecord]) -> int | None:
        matches = [
            (intersection(bbox, section["bbox"]), section["id"]) for section in sections
        ]
        if not matches or max(matches)[0] < 0.3 * area(bbox):
            return None
        return max(matches)[1]

    def update(
        self, frame: int, active_boxes: list[Rect], sections: list[SectionRecord]
    ) -> tuple[list[ClusterRecord], int | None]:
        if frame - self.last_sample < self.sample_frames:
            available = set(range(len(self.current)))
            visible: list[ClusterRecord] = []
            for bbox, indices in group_boxes(active_boxes, self.geometry):
                match = max(
                    available,
                    key=lambda i: intersection(bbox, self.current[i].bbox),
                    default=None,
                )
                if match is None or intersection(
                    bbox, self.current[match].bbox
                ) < 0.2 * min(area(bbox), area(self.current[match].bbox)):
                    continue
                available.remove(match)
                record = self.current[match].record()
                record["bbox"] = bbox
                record["active_box_indices"] = indices
                record["section_id"] = self._section(bbox, sections)
                visible.append(record)
            latest = (
                self.latest_id
                if any(c["id"] == self.latest_id for c in visible)
                else None
            )
            return visible, latest
        self.last_sample = frame
        groups = group_boxes(active_boxes, self.geometry)
        previous_cells: set[tuple[int, int]] = set().union(
            *(cluster.cells for cluster in self.previous)
        )
        available = set(range(len(self.previous)))
        current: list[Cluster] = []
        growth_by_id: dict[int, int] = {}
        for bbox, indices in groups:
            cells = self._cells(active_boxes, indices)
            if not cells:
                continue
            match = max(
                available,
                key=lambda i: intersection(bbox, self.previous[i].bbox),
                default=None,
            )
            if match is not None and intersection(
                bbox, self.previous[match].bbox
            ) >= 0.2 * min(area(bbox), area(self.previous[match].bbox)):
                old = self.previous[match]
                available.remove(match)
                identifier = old.id
                last_growth = old.last_growth_frame
            else:
                identifier = self.next_id
                self.next_id += 1
                last_growth = None
            growth = len(cells - previous_cells)
            if growth >= 5:
                last_growth = frame
            cluster = Cluster(
                identifier,
                bbox,
                indices,
                cells,
                last_growth,
                self._section(bbox, sections),
            )
            current.append(cluster)
            growth_by_id[identifier] = growth
        self.previous = current
        self.current = current
        fresh = [
            cluster for cluster in current if cluster.last_growth_frame is not None
        ]
        self.latest_id = (
            max(
                fresh,
                key=lambda cluster: (
                    cluster.last_growth_frame,
                    growth_by_id[cluster.id],
                ),
            ).id
            if fresh
            else None
        )
        return [cluster.record() for cluster in current], self.latest_id


def active_sections_for(
    sections: list[SectionRecord],
    clusters: list[ClusterRecord],
    latest_cluster_id: int | None,
) -> tuple[list[ActiveSectionRecord], int | None]:
    cluster_ids: dict[int, list[int]] = {}
    latest_section_id: int | None = None
    for cluster in clusters:
        section_id = cluster["section_id"]
        if section_id is not None:
            cluster_ids.setdefault(section_id, []).append(cluster["id"])
        if cluster["id"] == latest_cluster_id:
            latest_section_id = section_id
    active: list[ActiveSectionRecord] = [
        {
            "id": section["id"],
            "bbox": section["bbox"],
            "observed": section["observed"],
            "cluster_ids": cluster_ids[section["id"]],
        }
        for section in sections
        if section["id"] in cluster_ids
    ]
    return active, latest_section_id
