"""Run settings: the toolkit's options, by section, as `--set section.key=value` gives them.

A stage's cache key holds only the sections it reads, so changing a setting reruns the stages it can
change and no others. Old names are still accepted: the flat ones (`tesseract_image=bilevel`), those of
sections that stages were once called by (`typography.fonts=0`), and those of the stage that did more once
(`first_read.tables=0`).
"""

from __future__ import annotations

from dataclasses import dataclass

KEYS_BY_SECTION: dict[str, tuple[str, ...]] = {
    "preprocess": ("enabled", "dpi", "target_letter", "min_rotation", "flatten_spread"),
    "tesseract": ("image", "models", "fraktur", "latin", "frk", "tessdata"),
    "first_read": ("engine",),
    "special_blocks": ("decoration", "tables"),
    "complete_read": ("second_reader", "leftovers"),
    "kraken": ("device", "latn", "latf"),
    "fete": ("device",),
    "font_loop": ("glyphs", "fonts", "check", "initials"),
    "structure": ("enabled",),
}
FULL_NAME_BY_FLAT_NAME = {
    "target_letter": "preprocess.target_letter", "min_rotation": "preprocess.min_rotation",
    "flatten_spread": "preprocess.flatten_spread",
    "tesseract_image": "tesseract.image", "tesseract_models": "tesseract.models",
    "tesseract_fraktur": "tesseract.fraktur", "tesseract_latin": "tesseract.latin", "tesseract_frk": "tesseract.frk",
    "tessdata": "tesseract.tessdata",
    "engine": "first_read.engine", "second_reader": "complete_read.second_reader",
    "decoration": "special_blocks.decoration",
    "kraken_device": "kraken.device", "kraken_latn": "kraken.latn", "kraken_latf": "kraken.latf",
    "glyphs": "font_loop.glyphs",
}
SECTION_BY_OLD_NAME = {"recognize": "first_read", "typography": "font_loop"}
FULL_NAME_BY_OLD_NAME = {  # of what stage 3 did before it was three stages
    "first_read.second_reader": "complete_read.second_reader", "first_read.leftovers": "complete_read.leftovers",
    "first_read.decoration": "special_blocks.decoration", "first_read.tables": "special_blocks.tables",
}


@dataclass(frozen=True)
class Settings:
    """Values by full name (section.key), as strings; a missing setting takes the tool's default."""

    values: tuple[tuple[str, str], ...] = ()

    def get(self, name: str, default: str | None = None) -> str | None:
        return dict(self.values).get(_to_full_name(name), default)

    def describe(self, sections: tuple[str, ...]) -> str:
        """The values of these sections, for a stage's cache key."""
        return ",".join(f"{k}={v}" for k, v in self.values if k.partition(".")[0] in sections)

    def to_dict(self) -> dict[str, str]:
        return dict(self.values)


def parse_settings(options: dict[str, str]) -> Settings:
    """Settings from `--set` options in either naming; unknown names are refused."""
    full = {_to_full_name(k): v for k, v in options.items()}
    return Settings(tuple(sorted(full.items())))


def _to_full_name(name: str) -> str:
    full_name = FULL_NAME_BY_FLAT_NAME.get(name, name)
    section, _, key = full_name.partition(".")
    current_name = f"{SECTION_BY_OLD_NAME.get(section, section)}.{key}"
    section, _, key = FULL_NAME_BY_OLD_NAME.get(current_name, current_name).partition(".")
    if key not in KEYS_BY_SECTION.get(section, ()):
        known = ", ".join(f"{s}.{k}" for s, keys in KEYS_BY_SECTION.items() for k in keys)
        raise ValueError(f"unknown setting {name!r}; known: {known}")
    return f"{section}.{key}"
