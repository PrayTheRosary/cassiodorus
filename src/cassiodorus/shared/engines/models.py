"""Which Tesseract models a book is read with: by script and language, and what each can write."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

from cassiodorus.shared.core.paths import MODELS as REPO_MODELS
from cassiodorus.shared.model import Decisions


# BCP 47 language -> Tesseract language model
LANGUAGE_MODELS = {"en": "eng", "fr": "fra", "de": "deu", "it": "ita", "es": "spa", "pt": "por", "ca": "cat",
                   "pl": "pol", "cs": "ces", "sv": "swe", "da": "dan", "nl": "nld", "hu": "hun", "la": "lat",
                   "ro": "ron", "vi": "vie", "el": "ell", "ru": "rus", "uk": "ukr", "he": "heb"}
# Script -> model. Only the Latin and Fraktur script models are installed; the others use a language model.
SCRIPT_MODELS = {"Latn": "Latin", "Latf": "Fraktur", "Grek": "ell", "Cyrl": "rus", "Hebr": "heb"}
# How the book's model is built from its script and languages:
#   script: the script model only;  lang: the language models;  lang+script: both (slower, wider charset)
MODEL_MODES = ("script", "lang", "lang+script")


def pick_model(spec: str, languages: tuple[str, ...]) -> str:
    """A script model from a spec: "Model", or per language "de:Latin_ce,*:Latin" (first listed language
    of the book that has an entry; * for the rest)."""
    if ":" not in spec:
        return spec
    table = dict(item.split(":", 1) for item in spec.split(","))
    return next((table[lang] for lang in languages if lang in table), table.get("*", ""))


def book_model(script: str, languages: tuple[str, ...], mode: str, fraktur: str = "Fraktur", latin: str = "Latin",
               frk: bool = True) -> str:
    """Tesseract -l value for a book. Fraktur books keep the Fraktur script model (plus frk for German):
    the language models for German, Danish etc. are trained on Antiqua. fraktur and latin name the script
    models to use (e.g. our fine-tuned ones), and mode one of MODEL_MODES, all as pick_model specs
    ("vi:script,*:lang+script": a language whose own script model is trained needs no language model)."""
    mode = pick_model(mode, languages) or "lang+script"
    if script == "Latf":
        # frk (German Fraktur) alongside the script model: 1.7% vs 3.0% adjusted CER on dev German Fraktur
        return pick_model(fraktur, languages) + ("+frk" if frk and "de" in languages else "")
    script_model = pick_model(latin, languages) if script == "Latn" else SCRIPT_MODELS.get(script, "Latin")
    langs = [LANGUAGE_MODELS[lang] for lang in languages if lang in LANGUAGE_MODELS]
    if mode == "script" or not langs:
        return script_model
    if mode == "lang":
        return "+".join(langs)
    return "+".join(langs + [script_model])


ALPHABETS = REPO_MODELS / "alphabets"
SYSTEM_TESSDATA = Path("/usr/share/tesseract-ocr/5/tessdata")
MISSING_LETTER_SHARE = 0.001  # a letter the book uses this often (of all letters read)...
MISSING_LETTER_COUNT = 3  # ...and at least this many times...
MISSING_LETTER_WORDS = 2  # ...in this many different words must be in every model the book is read with


def model_alphabet(name: str, tessdata: str = "") -> frozenset[str]:
    """The characters a Tesseract model can write (its LSTM unicharset); empty if the model is not found.
    Kept in models/alphabets/, keyed by the model file's size and time."""
    path = (Path(tessdata) if tessdata else SYSTEM_TESSDATA) / f"{name}.traineddata"
    if not path.exists():
        return frozenset()
    real = path.resolve()
    stat = real.stat()
    key = hashlib.sha256(f"{real}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    cached = ALPHABETS / f"{name}-{key}.txt"
    if not cached.exists():
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / f"{name}."
            subprocess.run(["combine_tessdata", "-u", str(real), str(prefix)], capture_output=True, check=True)
            lines = Path(f"{prefix}lstm-unicharset").read_text(encoding="utf-8").splitlines()[1:]
        ALPHABETS.mkdir(parents=True, exist_ok=True)
        cached.write_text("\n".join(ln.split(" ", 1)[0] for ln in lines if ln.strip()), encoding="utf-8")
    return frozenset(cached.read_text(encoding="utf-8").splitlines())


def missing_letters(text: str, alphabet: frozenset[str]) -> list[str]:
    """Letters `text` uses often (MISSING_LETTER_SHARE, MISSING_LETTER_COUNT) inside words, that
    `alphabet` lacks. Only letters in words of two letters or more, and in MISSING_LETTER_WORDS different
    words, count: a symbol or ornament read as a letter stands alone (Marinetti: "Ø" four times)."""
    words = [w for w in (t.strip(".,;:!?()[]«»\"'’-") for t in unicodedata.normalize("NFC", text).split())
             if sum(ch.isalpha() for ch in w) >= 2]
    letters = Counter(ch for w in words for ch in w if ch.isalpha())
    spread = Counter(ch for w in set(words) for ch in set(w) if ch.isalpha())
    total = sum(letters.values())
    return sorted(ch for ch, n in letters.items()
                  if n >= MISSING_LETTER_COUNT and n >= MISSING_LETTER_SHARE * total
                  and spread[ch] >= MISSING_LETTER_WORDS and ch not in alphabet)


def complete_models(model: str, script_text: str, tessdata: str = "") -> tuple[str, list[str]]:
    """Drop from a combined -l value each language model that lacks letters the script model reads often
    in the book (Tesseract's lat has no æ, œ or ú, which liturgical Latin is full of; read with it, æ
    comes out as "se"). Returns the -l value and a note per model dropped."""
    parts = model.split("+")
    if len(parts) < 2:
        return model, []
    keep, notes = [], []
    for part in parts:
        if part in LANGUAGE_MODELS.values():
            alphabet = model_alphabet(part, tessdata)
            missing = missing_letters(script_text, alphabet) if alphabet else []
            if missing:
                notes.append(f"language model {part} dropped: it cannot write {' '.join(missing)}, "
                             "which the book uses")
                continue
        keep.append(part)
    return "+".join(keep), notes


def book_models(decisions: Decisions | None) -> dict[str, str]:
    """Script -> Tesseract model for this book: the probe's choice for the book's script, defaults for the rest."""
    return {**SCRIPT_MODELS, **(decisions.models if decisions else {})}


def book_script(decisions: Decisions | None) -> str:
    return decisions.script if decisions else "Latn"
