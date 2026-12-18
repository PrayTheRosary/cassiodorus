"""Run profiles: which kinds of backend a run may use, and its confidence thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class BackendKind(StrEnum):
    LOCAL = "local"  # runs on this machine's CPU
    GPU = "gpu"  # our own models on a rented GPU machine
    API = "api"  # an external service


@dataclass(frozen=True)
class Profile:
    name: str
    allowed: frozenset[BackendKind]
    escalate_below: float  # a read under this confidence is retried on the next allowed backend
    fallback_below: float  # the best read under this keeps the region as an image, flagged
    max_font_iterations: int
    font_loop_min_gain: float  # stop the typography loop when the mean page match improves less than this
    # Word relabelling inside the typography loop. Starting guesses, to be tuned on the dev split.
    relabel_margin: float  # a word changes style or script only when another one matches better by this much
    min_style_support: int  # a style needs glyphs from at least this many words before it can claim a word

    @property
    def allow_network(self) -> bool:
        return self.allowed != frozenset({BackendKind.LOCAL})


PROFILES: dict[str, Profile] = {p.name: p for p in (
    Profile("local", frozenset({BackendKind.LOCAL}), 0.90, 0.60, 5, 0.002, 0.02, 20),
    Profile("hybrid", frozenset({BackendKind.LOCAL, BackendKind.GPU, BackendKind.API}), 0.90, 0.60, 5, 0.002, 0.02, 20),
    Profile("max-quality", frozenset({BackendKind.LOCAL, BackendKind.GPU, BackendKind.API}), 0.98, 0.50, 10, 0.0005,
            0.01, 20),
)}


def get_profile(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; choose from {', '.join(PROFILES)}") from None
