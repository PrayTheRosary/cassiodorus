"""Script plugins: what the pipeline knows about each writing system.

Adding a script (Church Slavonic, later others) means adding an entry here plus its recognizers;
the core never branches on a script code directly.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from cassiodorus.shared.model import Direction


class Support(StrEnum):
    FULL = "full"  # recognized, fonts rebuilt
    DESIGN_CHECK = "design-check"  # must run end to end; regions go through the image fallback for now
    FALLBACK = "fallback"  # known but out of scope: always the image fallback, flagged


@dataclass(frozen=True)
class ScriptInfo:
    code: str  # ISO 15924
    name: str
    direction: Direction
    support: Support
    polyglossia: str  # LaTeX language name for the page-for-page output ("" if none)
    has_stacked_marks: bool  # letters routinely carry combining marks (affects glyph splitting, font anchors)


SCRIPTS: dict[str, ScriptInfo] = {s.code: s for s in (
    ScriptInfo("Latn", "Latin", Direction.LTR, Support.FULL, "english", True),
    ScriptInfo("Latf", "Latin (Fraktur)", Direction.LTR, Support.FULL, "german", True),
    ScriptInfo("Grek", "Greek", Direction.LTR, Support.DESIGN_CHECK, "greek", True),
    ScriptInfo("Cyrl", "Cyrillic", Direction.LTR, Support.DESIGN_CHECK, "russian", False),
    ScriptInfo("Hebr", "Hebrew", Direction.RTL, Support.DESIGN_CHECK, "hebrew", True),
    ScriptInfo("Cyrs", "Church Slavonic", Direction.LTR, Support.FALLBACK, "", True),
)}


def script_info(code: str) -> ScriptInfo:
    try:
        return SCRIPTS[code]
    except KeyError:
        return ScriptInfo(code, f"unknown ({code})", Direction.LTR, Support.FALLBACK, "", False)


def graphemes(text: str) -> list[str]:
    """Split text into base letters with their combining marks attached.

    Keeps NFC-composed letters whole and attaches stacked marks (Vietnamese ầ, polytonic ᾧ, Hebrew points)
    to their base, which is the unit the glyph clusterer and font builder work in.
    """
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        if out and unicodedata.category(ch).startswith("M"):
            out[-1] += ch
        else:
            out.append(ch)
    return out


# LaTeX (polyglossia) names for the languages in scope; keys are BCP 47 codes.
POLYGLOSSIA: dict[str, str] = {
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
_LOOKALIKES = {ch: group for group in _LOOKALIKE_GROUPS for ch in group if ch}


def _letter_script(ch: str) -> str | None:
    if not unicodedata.category(ch).startswith("L"):
        return None
    return _SCRIPT_BY_NAME.get(unicodedata.name(ch, "").split(" ", 1)[0])


def _scripts_in(text: str) -> list[str]:
    return [s for s in (_letter_script(ch) for ch in text) if s]


def text_script(text: str) -> str | None:
    """The script most of the text's letters belong to; None when it has no letters.

    Fraktur and Antiqua are both Latin here: the typeface cannot be read from the characters.
    """
    found = _scripts_in(text)
    return max(set(found), key=found.count) if found else None


def mixed_scripts(text: str) -> bool:
    return len(set(_scripts_in(text))) > 1


def to_script(text: str, target: str) -> str:
    """Replace letters from other scripts with their look-alikes in `target`, where one exists.

    A Latin model reading "Москва" can return a mix such as "Mocквa"; this resolves the look-alike
    letters once the word's script is known. Letters with no look-alike are left alone.
    """
    target = "Latn" if target == "Latf" else target
    if target not in _GROUP_SCRIPTS:
        return text
    column = _GROUP_SCRIPTS.index(target)
    out = []
    for ch in text:
        group = _LOOKALIKES.get(ch)
        out.append(group[column] or ch if group and _letter_script(ch) != target else ch)
    return "".join(out)
