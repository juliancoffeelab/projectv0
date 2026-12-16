import gzip
import json
from pathlib import Path

from pydantic import TypeAdapter


def parse[T](text: str | bytes, kind: type[T]) -> T:
    TypeAdapter(kind).validate_json(text, strict=True)
    value: T = json.loads(text)
    return value


def read[T](path: Path, kind: type[T]) -> T:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            return parse(stream.read(), kind)
    return parse(path.read_bytes(), kind)


def read_lines[T](path: Path, kind: type[T]) -> list[T]:
    adapter = TypeAdapter(kind)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        rows: list[T] = []
        for line in stream:
            adapter.validate_json(line, strict=True)
            rows.append(json.loads(line))
        return rows
