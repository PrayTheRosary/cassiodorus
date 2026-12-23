"""Script plugins: what the pipeline knows about each writing system.

Adding a script (Church Slavonic, later others) means adding an entry here plus its recognizers;
the core never branches on a script code directly.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from cassiodorus.shared.model import Direction


class SupportLevel(StrEnum):
    FULL = "full"  # recognized, fonts rebuilt
    DESIGN_CHECK = "design-check"  # must run end to end; regions go through the image fallback for now
    FALLBACK = "fallback"  # known but out of scope: always the image fallback, flagged


@dataclass(frozen=True)
class ScriptInfo:
    code: str  # ISO 15924
    name: str
    direction: Direction
    support: SupportLevel
    polyglossia: str  # LaTeX language name for the page-for-page output ("" if none)
    has_stacked_marks: bool  # letters routinely carry combining marks (affects glyph splitting, font anchors)


SCRIPTS: dict[str, ScriptInfo] = {s.code: s for s in (
    ScriptInfo("Latn", "Latin", Direction.LTR, SupportLevel.FULL, "english", True),
    ScriptInfo("Latf", "Latin (Fraktur)", Direction.LTR, SupportLevel.FULL, "german", True),
    ScriptInfo("Grek", "Greek", Direction.LTR, SupportLevel.DESIGN_CHECK, "greek", True),
    ScriptInfo("Cyrl", "Cyrillic", Direction.LTR, SupportLevel.DESIGN_CHECK, "russian", False),
    ScriptInfo("Hebr", "Hebrew", Direction.RTL, SupportLevel.DESIGN_CHECK, "hebrew", True),
    ScriptInfo("Cyrs", "Church Slavonic", Direction.LTR, SupportLevel.FALLBACK, "", True),
)}


# LaTeX (polyglossia) names for the languages in scope; keys are BCP 47 codes.
POLYGLOSSIA_LANGUAGES: dict[str, str] = {
    "en": "english", "fr": "french", "de": "german", "it": "italian", "es": "spanish", "pt": "portuguese",
    "ca": "catalan", "pl": "polish", "cs": "czech", "sv": "swedish", "da": "danish", "nl": "dutch",
    "hu": "hungarian", "la": "latin", "ro": "romanian", "vi": "vietnamese", "el": "greek", "ru": "russian",
    "uk": "ukrainian", "he": "hebrew",
}

_SCRIPT_BY_NAME = {"LATIN": "Latn", "CYRILLIC": "Cyrl", "GREEK": "Grek", "HEBREW": "Hebr"}

# Letters printed alike in two or three scripts, as (Latin, Cyrillic, Greek); "" = no look-alike there.
# Pixels cannot tell these apart; the rest of the word can.
_LOOKALIKE_GROUPS = (
    ("A", "А", "Α"), ("B", "В", "Β"), ("C", "С", ""), ("E", "Е", "Ε"), ("H", "Н", "Η"), ("I", "І", "Ι"),
    ("J", "Ј", ""), ("K", "К", "Κ"), ("M", "М", "Μ"), ("N", "", "Ν"), ("O", "О", "Ο"), ("P", "Р", "Ρ"),
    ("S", "Ѕ", ""), ("T", "Т", "Τ"), ("X", "Х", "Χ"), ("Y", "", "Υ"), ("Z", "", "Ζ"),
    ("a", "а", ""), ("c", "с", ""), ("e", "е", ""), ("i", "і", ""), ("j", "ј", ""), ("o", "о", "ο"),
    ("p", "р", "ρ"), ("s", "ѕ", ""), ("v", "", "ν"), ("x", "х", ""), ("y", "у", ""),
)
_GROUP_SCRIPTS = ("Latn", "Cyrl", "Grek")
_GROUP_BY_LETTER = {ch: group for group in _LOOKALIKE_GROUPS for ch in group if ch}


def to_script(text: str, target: str) -> str:
    """Replace letters from other scripts with their look-alikes in `target`, where one exists.

    A Latin model reading "Москва" can return a mix such as "Mocквa"; this resolves the look-alike
    letters once the word's script is known. Letters with no look-alike are left alone.
    """
    target = "Latn" if target == "Latf" else target
    if target not in _GROUP_SCRIPTS:
        return text
    column = _GROUP_SCRIPTS.index(target)
    characters = []
    for character in text:
        group = _GROUP_BY_LETTER.get(character)
        characters.append(group[column] or character if group
                          and _find_letter_script(character) != target else character)
    return "".join(characters)


def get_script_info(code: str) -> ScriptInfo:
    try:
        return SCRIPTS[code]
    except KeyError:
        return ScriptInfo(code, f"unknown ({code})", Direction.LTR, SupportLevel.FALLBACK, "", False)


def split_graphemes(text: str) -> list[str]:
    """Split text into base letters with their combining marks attached.

    Keeps NFC-composed letters whole and attaches stacked marks (Vietnamese ầ, polytonic ᾧ, Hebrew points)
    to their base, which is the unit the glyph clusterer and font builder work in.
    """
    graphemes: list[str] = []
    for character in unicodedata.normalize("NFC", text):
        if graphemes and unicodedata.category(character).startswith("M"):
            graphemes[-1] += character
        else:
            graphemes.append(character)
    return graphemes


def find_text_script(text: str) -> str | None:
    """The script most of the text's letters belong to; None when it has no letters.

    Fraktur and Antiqua are both Latin here: the typeface cannot be read from the characters.
    """
    found = _find_letter_scripts(text)
    return max(set(found), key=found.count) if found else None


def has_mixed_scripts(text: str) -> bool:
    return len(set(_find_letter_scripts(text))) > 1


def _find_letter_scripts(text: str) -> list[str]:
    return [s for s in (_find_letter_script(ch) for ch in text) if s]


def _find_letter_script(character: str) -> str | None:
    if not unicodedata.category(character).startswith("L"):
        return None
    return _SCRIPT_BY_NAME.get(unicodedata.name(character, "").split(" ", 1)[0])
