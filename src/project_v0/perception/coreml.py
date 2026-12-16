from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypedDict

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from pathlib import Path


class ArrayType(Protocol):
    @property
    def shape(self) -> Sequence[int]: ...


class FeatureType(Protocol):
    @property
    def multiArrayType(self) -> ArrayType: ...


class Feature(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def type(self) -> FeatureType: ...


class SpecDescription(Protocol):
    @property
    def input(self) -> Sequence[Feature]: ...

    @property
    def output(self) -> Sequence[Feature]: ...


class Spec(Protocol):
    @property
    def description(self) -> SpecDescription: ...


class CoreMLModel[In](Protocol):
    def get_spec(self) -> Spec: ...

    def predict(self, data: Mapping[str, In]) -> Mapping[str, NDArray[np.float32]]: ...


RECEIPT = "coreml.json"
"""In `models/`: one `PackageEntry` per exported `.mlpackage`, written by
`scripts/export_coreml.py`."""


class PackageEntry(TypedDict):
    file: str
    sha256: str
    source_sha256: str


def package_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(file.relative_to(path).as_posix().encode() + b"\0")
        with file.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


class Loaded[In](NamedTuple):
    model: CoreMLModel[In]
    input: str
    outputs: dict[str, tuple[int, ...]]


def load[In](path: Path) -> Loaded[In]:
    import coremltools as ct

    model: CoreMLModel[In] = ct.models.MLModel(
        str(path), compute_units=ct.ComputeUnit.ALL
    )
    spec = model.get_spec().description
    assert len(spec.input) == 1, f"{path.name} must take one input"
    return Loaded(
        model,
        spec.input[0].name,
        {o.name: tuple(o.type.multiArrayType.shape) for o in spec.output},
    )
