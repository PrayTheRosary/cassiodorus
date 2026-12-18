"""JSON round-trip for the document model: the format stages hand to each other."""

from __future__ import annotations

import json
import types
from dataclasses import asdict, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from .document import MODEL_VERSION, Book


def _build(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        inner = [a for a in get_args(tp) if a is not type(None)]
        return _build(inner[0], value)
    if origin is list:
        (inner,) = get_args(tp)
        return [_build(inner, v) for v in value]
    if origin is tuple:
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_build(args[0], v) for v in value)
        return tuple(_build(a, v) for a, v in zip(args, value))
    if is_dataclass(tp):
        hints = get_type_hints(tp)
        return tp(**{f.name: _build(hints[f.name], value[f.name]) for f in fields(tp) if f.name in value})
    if isinstance(tp, type) and issubclass(tp, Enum):
        return tp(value)
    return value


def book_to_dict(book: Book) -> dict:
    return asdict(book)


def book_from_dict(data: dict) -> Book:
    version = data.get("model_version")
    if version != MODEL_VERSION:
        raise ValueError(f"document model version {version}, expected {MODEL_VERSION}")
    return _build(Book, data)


def dump_book(book: Book, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(book_to_dict(book), ensure_ascii=False, indent=1))
    tmp.replace(path)  # atomic: an interrupted stage never leaves a half-written book


def load_book(path: Path) -> Book:
    return book_from_dict(json.loads(path.read_text()))
