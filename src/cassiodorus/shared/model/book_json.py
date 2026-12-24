"""JSON round-trip for the document model: the format stages hand to each other."""

from __future__ import annotations

import functools
import json
import types
from dataclasses import asdict, fields, is_dataclass
from enum import Enum
from collections.abc import Callable
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from .document import MODEL_VERSION, Book, Region


def load_book(path: Path) -> Book:
    return build_book_from_dict(json.loads(path.read_text()))


def build_book_from_dict(data: dict) -> Book:
    version = data.get("model_version")
    if version != MODEL_VERSION:
        raise ValueError(f"document model version {version}, expected {MODEL_VERSION}")
    return _make_builder(Book)(data)


def build_regions_from_json(text: str) -> list[Region]:
    return _make_builder(list[Region])(json.loads(text))


def convert_book_to_dict(book: Book) -> dict:
    return asdict(book)


def dump_book(book: Book, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(encode_book_json(book))
    temporary_path.replace(path)  # atomic: an interrupted stage never leaves a half-written book


def encode_book_json(book: Book | list[Region]) -> str:
    """The book, or regions of it, as compact JSON: whitespace made a stage's book.json more than twice the size."""
    return json.dumps(book, ensure_ascii=False, separators=(",", ":"), default=_to_shallow_dict)


@functools.lru_cache(maxsize=None)
def _make_builder(value_type: Any) -> Callable[[Any], Any]:
    """A function turning JSON data into a value of type `value_type`; made once per type, since looking up a
    dataclass's fields and type hints for each of a book's million glyphs took most of a load."""
    origin = get_origin(value_type)
    if origin in (Union, types.UnionType):
        build_inner = _make_builder(next(a for a in get_args(value_type) if a is not type(None)))
        return lambda v: None if v is None else build_inner(v)
    if origin is list:
        build_inner = _make_builder(get_args(value_type)[0])
        if build_inner is _return_unchanged:
            return lambda v: None if v is None else list(v)
        return lambda v: None if v is None else [build_inner(x) for x in v]
    if origin is tuple:
        type_args = get_args(value_type)
        if len(type_args) == 2 and type_args[1] is Ellipsis:
            build_inner = _make_builder(type_args[0])
            return lambda v: None if v is None else tuple(build_inner(x) for x in v)
        part_builders = [_make_builder(a) for a in type_args]
        return lambda v: None if v is None else tuple(b(x) for b, x in zip(part_builders, v))
    if is_dataclass(value_type):
        field_builders: list[tuple[str, Callable[[Any], Any]]] = []  # filled on first use: types can nest themselves

        def build(value: Any) -> Any:
            if value is None:
                return None
            if not field_builders:
                hints = get_type_hints(value_type)
                field_builders.extend((f.name, _make_builder(hints[f.name])) for f in fields(value_type))
            return value_type(**{name: b(value[name]) for name, b in field_builders if name in value})

        return build
    if isinstance(value_type, type) and issubclass(value_type, Enum):
        return lambda v: None if v is None else value_type(v)
    return _return_unchanged


def _return_unchanged(value: Any) -> Any:
    return value


def _to_shallow_dict(value: Any) -> dict:
    """One dataclass as a dict of its fields, for json.dumps to encode the rest: the same JSON as
    asdict(), without asdict's deep copy (5 times faster on a large book)."""
    if is_dataclass(value):
        return {name: getattr(value, name) for name in _list_field_names(type(value))}
    raise TypeError(f"cannot write {type(value).__name__} into a book")


@functools.lru_cache(maxsize=None)
def _list_field_names(dataclass_type: type) -> tuple[str, ...]:
    return tuple(f.name for f in fields(dataclass_type))
