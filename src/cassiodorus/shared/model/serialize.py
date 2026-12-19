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

from .document import MODEL_VERSION, Book


def _identity(value: Any) -> Any:
    return value


@functools.lru_cache(maxsize=None)
def _builder(tp: Any) -> Callable[[Any], Any]:
    """A function turning JSON data into a value of type `tp`; made once per type, since looking up a
    dataclass's fields and type hints for each of a book's million glyphs took most of a load."""
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        inner = _builder(next(a for a in get_args(tp) if a is not type(None)))
        return lambda v: None if v is None else inner(v)
    if origin is list:
        inner = _builder(get_args(tp)[0])
        if inner is _identity:
            return lambda v: None if v is None else list(v)
        return lambda v: None if v is None else [inner(x) for x in v]
    if origin is tuple:
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            inner = _builder(args[0])
            return lambda v: None if v is None else tuple(inner(x) for x in v)
        parts = [_builder(a) for a in args]
        return lambda v: None if v is None else tuple(b(x) for b, x in zip(parts, v))
    if is_dataclass(tp):
        named: list[tuple[str, Callable[[Any], Any]]] = []  # filled on first use: types can nest themselves

        def build(value: Any) -> Any:
            if value is None:
                return None
            if not named:
                hints = get_type_hints(tp)
                named.extend((f.name, _builder(hints[f.name])) for f in fields(tp))
            return tp(**{name: b(value[name]) for name, b in named if name in value})

        return build
    if isinstance(tp, type) and issubclass(tp, Enum):
        return lambda v: None if v is None else tp(v)
    return _identity


def book_to_dict(book: Book) -> dict:
    return asdict(book)


def book_from_dict(data: dict) -> Book:
    version = data.get("model_version")
    if version != MODEL_VERSION:
        raise ValueError(f"document model version {version}, expected {MODEL_VERSION}")
    return _builder(Book)(data)


@functools.lru_cache(maxsize=None)
def _field_names(tp: type) -> tuple[str, ...]:
    return tuple(f.name for f in fields(tp))


def _shallow(value: Any) -> dict:
    """One dataclass as a dict of its fields, for json.dumps to encode the rest: the same JSON as
    asdict(), without asdict's deep copy (5 times faster on a large book)."""
    if is_dataclass(value):
        return {name: getattr(value, name) for name in _field_names(type(value))}
    raise TypeError(f"cannot write {type(value).__name__} into a book")


def book_json(book: Book) -> str:
    """The book as compact JSON: whitespace made a stage's book.json more than twice the size."""
    return json.dumps(book, ensure_ascii=False, separators=(",", ":"), default=_shallow)


def dump_book(book: Book, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(book_json(book))
    tmp.replace(path)  # atomic: an interrupted stage never leaves a half-written book


def load_book(path: Path) -> Book:
    return book_from_dict(json.loads(path.read_text()))
